"""Compact release readers. Only five sensor arrays and two masked events are admissible."""

from dataclasses import dataclass
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from training.revision_v2.contracts import check

SHAPES = ((3, 128, 128), (4, 5), (16, 384), (3, 128, 192), (16, 24, 384))
ARMS = ("constant", "hand", "station", "additive", "bilinear", "neural")
SEEDS = (22651, 22652, 22653)


@dataclass(frozen=True)
class Encoder:
    means: tuple
    basis: tuple

    @classmethod
    def learn(cls, parts):
        n = len(parts[0])
        means = []
        scaled = []
        norm = []
        for x in parts:
            x = np.asarray(x, dtype=np.float64).reshape(n, -1)
            mu = x.mean(0)
            centered = x - mu
            rms = float(np.sqrt((centered**2).sum() / n))
            check(rms > 1e-12 and np.isfinite(rms), "Uninformative modality")
            norm.append(rms)
            means.append(mu)
            scaled.append(centered / rms)
        # The Gram matrix is confined to fitting. Inference stores only means
        # and four orthogonal linear projections per side, with scales folded in.
        gram = sum(x @ x.T for x in scaled)
        eigen, axes = np.linalg.eigh(gram)
        check(eigen[-4] > eigen[-1] * 1e-12, "Insufficient sensory rank")
        top = axes[:, -4:] / np.sqrt(eigen[-4:])[None, :]
        top *= np.where(top[np.argmax(abs(top), axis=0), np.arange(4)] < 0, -1.0, 1.0)
        projection = tuple(x.T @ top for x in scaled)
        check(
            np.allclose(sum(x.T @ x for x in projection), np.eye(4), atol=1e-8), "Broken sensor map"
        )
        return cls(
            tuple(means),
            tuple(x / (s * np.sqrt(len(parts))) for x, s in zip(projection, norm, strict=True)),
        )

    def __call__(self, parts):
        return sum(
            (x.reshape(len(x), -1) - m) @ w
            for x, m, w in zip(parts, self.means, self.basis, strict=True)
        )


def design(h, v, arm):
    check(h.shape == v.shape == (len(h), 4) and arm in ARMS[:-1], "Unexpected readout")
    cols = [np.ones((len(h), 1))]
    if arm in ("hand", "additive", "bilinear"):
        cols.append(h)
    if arm in ("station", "additive", "bilinear"):
        cols.append(v)
    if arm == "bilinear":
        cols.append((h[:, :, None] * v[:, None, :]).reshape(len(h), 16))
    return np.concatenate(cols, axis=1)


def eligible(y):
    check(
        y.shape == (len(y), 2) and np.array_equal(np.isnan(y[:, 1]), y[:, 0] == 0),
        "Censored outcomes required",
    )
    for col in y.T:
        check(set(col[~np.isnan(col)]) == {0.0, 1.0}, "Missing class in fitting role")


def newton(x, y):
    valid = np.isfinite(y)
    x, y = x[valid], y[valid]
    check(set(y) == {0.0, 1.0}, "No label contrast")
    reg = np.eye(x.shape[1]) * 0.01
    reg[0, 0] = 0.0
    w = np.zeros(x.shape[1])

    def cost(w):
        z = x @ w
        return np.mean(np.logaddexp(0.0, z) - z * y) + 0.5 * w @ reg @ w

    for _ in range(60):
        p = np.exp(-np.logaddexp(0.0, -(x @ w)))
        grad = x.T @ (p - y) / len(x) + reg @ w
        if np.max(abs(grad)) < 1e-9:
            return w
        hess = x.T @ (x * (p * (1.0 - p))[:, None]) / len(x) + reg
        step = np.linalg.solve(hess, grad)
        for k in range(35):
            updated = w - step * (0.5**k)
            if cost(updated) <= cost(w) - 1e-4 * (0.5**k) * (grad @ step) + 1e-15:
                break
        else:
            raise ValueError("Newton step failed")
        w = updated
    raise ValueError("Unconverged response")


class Interaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.hand = nn.Linear(4, 4)
        self.station = nn.Linear(4, 4)
        self.out = nn.Linear(24, 2)

    def forward(self, h, v):
        a = h + self.hand(h).tanh()
        b = v + self.station(v).tanh()
        return self.out(torch.cat([a, b, (a[:, :, None] * b[:, None, :]).flatten(1)], 1))


def neural(h, v, y, seed):
    torch.manual_seed(seed)
    head = Interaction().double()
    x, z, target = map(torch.from_numpy, (h, v, y))
    mask = target.isfinite()
    weights = list(head.parameters())
    m = [torch.zeros_like(w) for w in weights]
    r = [torch.zeros_like(w) for w in weights]
    trace = []
    for t in range(1, 201):
        pred = head(x, z)
        loss = sum(
            F.binary_cross_entropy_with_logits(pred[keep, j], target[keep, j])
            for j, keep in enumerate(mask.T)
        )
        loss = loss + 0.0005 * sum(w.square().sum() for w in weights if w.ndim > 1)
        check(torch.isfinite(loss), "Neural divergence")
        trace.append(float(loss.detach()))
        head.zero_grad(set_to_none=True)
        loss.backward()
        # Fixed Adam updates without dynamically imported optimizer machinery.
        with torch.no_grad():
            for w, a, b in zip(weights, m, r, strict=True):
                a.mul_(0.9).add_(w.grad, alpha=0.1)
                b.mul_(0.999).addcmul_(w.grad, w.grad, value=0.001)
                w.addcdiv_(a / (1 - 0.9**t), (b / (1 - 0.999**t)).sqrt() + 1e-8, value=-0.02)
    head.zero_grad(set_to_none=True)
    return head.eval().requires_grad_(False), trace


def validate(parts):
    n = len(parts[0])
    check(
        n > 0
        and all(
            x.shape == (n, *s) and x.dtype == np.float32 and np.isfinite(x).all()
            for x, s in zip(parts, SHAPES, strict=True)
        ),
        "Non-sensor input",
    )


class Suite:
    def __init__(self, parts, y):
        validate(parts)
        eligible(y)
        check(len(y) == len(parts[0]) and y.dtype == np.float64, "Unaligned responses")
        self.hand = Encoder.learn(parts[:3])
        self.station = Encoder.learn(parts[3:])
        h, v = self.hand(parts[:3]), self.station(parts[3:])
        self.weights = {}
        for arm in ARMS[:-1]:
            d = design(h, v, arm)
            self.weights[arm] = np.stack([newton(d, col) for col in y.T], axis=1)
        self.members, self.losses = zip(*(neural(h, v, y, k) for k in SEEDS), strict=True)

    def fingerprint(self):
        sha = hashlib.sha256()
        for array in (
            *self.hand.means,
            *self.hand.basis,
            *self.station.means,
            *self.station.basis,
            *self.weights.values(),
            *(w.numpy() for head in self.members for w in head.parameters()),
        ):
            check(np.isfinite(array).all(), "Non-finite fit")
            sha.update(array.tobytes())
        return sha.hexdigest()

    @torch.no_grad()
    def grid(self, parts):
        validate(parts)
        n = len(parts[0])
        h = np.repeat(self.hand(parts[:3]), n, axis=0)
        v = np.tile(self.station(parts[3:]), (n, 1))

        def pair(t):
            return t.reshape(n, n, 2).tolist()

        out = {}
        for arm, w in self.weights.items():
            out[arm] = [pair(np.exp(-np.logaddexp(0, -design(h, v, arm) @ w)))]
        out["neural"] = [
            pair(head(torch.from_numpy(h), torch.from_numpy(v)).sigmoid().numpy())
            for head in self.members
        ]
        return out
