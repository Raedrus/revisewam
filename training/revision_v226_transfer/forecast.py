"""A-only pickup model. The caller supplies strictly causal features and measured grip targets."""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import check, digest
from training.revision_v226_release.model import Encoder, SEEDS

EFFECTS = ("fast", "slow", "direct", "blind", "combined")
NAMES = ("command", "vision", *EFFECTS)


def blocks(x, which):
    check(which in NAMES and x.shape[-1] == 22, "Wrong predictor")
    own = x.clone()
    if which == "command":
        own[..., 2:] = 0.0
    elif which == "vision":
        own[..., 10:] = 0.0
    return own


def fixed_scale(x):
    mu = x.mean(0)
    std = x.std(0)
    # Remove columns with zero training variance.
    return mu, np.divide(1.0, std, out=np.zeros_like(std), where=std > 1e-7)


@dataclass(frozen=True)
class Standard:
    eye: Encoder
    mean: np.ndarray
    slope: np.ndarray

    @classmethod
    def fit(cls, keys, goals, effects):
        check(
            keys.shape == (len(goals), 12288)
            and goals.shape[1:] == (6,)
            and effects.shape == (len(goals), 3, len(EFFECTS), 12),
            "Wrong training block",
        )
        eye = Encoder.learn((keys,))
        parts = cls.project(eye, keys, goals, effects)
        mean, slope = fixed_scale(parts)
        mean[:, :, :2] = 0.0
        slope[:, :, :2] = 1.0
        return cls(eye, mean, slope)

    @staticmethod
    def project(eye, keys, goals, effects):
        front = np.column_stack((goals[:, -2:], eye((keys,)), goals[:, :4]))
        return np.concatenate(
            (np.broadcast_to(front[:, None, None, :], (*effects.shape[:3], 10)), effects), axis=-1
        )

    def apply(self, keys, goals, effects):
        z = (self.project(self.eye, keys, goals, effects) - self.mean) * self.slope
        check(np.isfinite(z).all(), "Invalid reset evidence")
        return torch.from_numpy(z).float()


def mlp(seed, residual):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(22, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 8)
    )
    if residual:
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
    return model


def fit(x, target, cells, groups, seed, offset=None):
    check(
        x.ndim == 2
        and x.shape[1] == 22
        and target.shape == (len(x), 4)
        and groups.shape == (len(x),)
        and (cells is None or cells.shape == (len(x),)),
        "Misaligned pickup targets",
    )
    corr = offset is not None
    model = mlp(seed, corr)
    optim = torch.optim.AdamW(
        model.parameters(), lr=0.001 if corr else 0.002, weight_decay=0.01, foreach=False
    )
    weights = torch.zeros(len(groups))
    for owner in groups.unique():
        mask = groups == owner
        weights[mask] = 1.0 / mask.sum()
    weights /= weights.sum()
    start = None
    for _ in range(120):
        optim.zero_grad(set_to_none=True)
        pred = model(x)
        if corr:
            pred = pred + offset
        losses = (pred[:, 4:] - target).square().mean(-1)
        if cells is not None:
            losses = losses + F.cross_entropy(pred[:, :4], cells, reduction="none")
            if corr:
                losses = losses + 0.05 * (
                    pred[:, :4].softmax(-1) - offset[:, :4].softmax(-1)
                ).square().mean(-1)
        loss = weights @ losses
        if start is None:
            start = float(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
    model.requires_grad_(False).eval()
    report = dict(
        first=start,
        final=float(loss.detach()),
        state=digest(b"".join(t.numpy().tobytes() for t in model.parameters())),
    )
    return model, report


def learn(x, targets, cells, groups, member):
    seed = SEEDS[member]
    check(len(groups.unique()) == 4 and len(x) == len(groups), "Need all training groups")
    cmd = blocks(x[:, member, 0], "command")
    check(
        torch.equal(cmd, blocks(x[:, member, -1], "command")), "Another path into command baseline"
    )
    held = torch.empty(len(cmd), 8)
    records = {}
    for i, group in enumerate(groups.unique()):
        test = groups == group
        learner, record = fit(
            cmd[~test], targets[~test], None if cells is None else cells[~test], groups[~test], seed
        )
        held[test] = learner(cmd[test])
        records[f"fold{i}"] = dict(record, fit=int((~test).sum()), test=int(test.sum()))
    prior, records["command"] = fit(cmd, targets, cells, groups, seed)
    children = {}
    for key in NAMES[1:]:
        j = 0 if key == "vision" else EFFECTS.index(key)
        inputs = blocks(x[:, member, j], key)
        children[key], records[key] = fit(inputs, targets, cells, groups, seed, held)
    return (prior, children), records


@torch.no_grad()
def forecast(fitted, x, member):
    base, children = fitted
    origin = base(blocks(x[:, member, 0], "command"))
    forecasts = [origin]
    for key in NAMES[1:]:
        j = 0 if key == "vision" else EFFECTS.index(key)
        delta = children[key](blocks(x[:, member, j], key))
        forecasts.append(origin + delta)
    y = torch.stack(forecasts, 0)
    check(torch.isfinite(y).all(), "Invalid A forecast")
    return torch.cat((y[..., :4].softmax(-1), y[..., 4:]), -1).numpy()
