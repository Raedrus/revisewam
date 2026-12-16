"""The A learner. Every target is the frozen sensor reader's hand code."""

from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import check, digest
from training.revision_v226_transfer import forecast as original
from . import visual as vis

SEEDS = original.SEEDS
CORRECTIONS = vis.ARMS[1:8]


def model(seed, correction):
    # With the added column disabled this starts at the inherited initialization.
    net = original.mlp(seed, correction)
    if correction:
        layer = nn.Linear(23, 32)
        with torch.no_grad():
            layer.weight[:, :22].copy_(net[0].weight)
            layer.weight[:, 22].zero_()
            layer.bias.copy_(net[0].bias)
        net[0] = layer
    return net


def correct(x, z, cells, groups, seed, offset):
    check(
        x.shape == (len(z), 23) and not offset.requires_grad and offset.shape == (len(z), 8),
        "Invalid correction",
    )
    net = model(seed, True)
    optim = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.01, foreach=False)
    weights = torch.zeros(len(groups))
    for owner in groups.unique():
        mask = groups == owner
        weights[mask] = 1.0 / mask.sum()
    weights /= weights.sum()
    check(torch.count_nonzero(net(x)).item() == 0, "Non-neutral initialization")
    for i in range(120):
        optim.zero_grad(set_to_none=True)
        pred = offset + net(x)
        losses = (pred[:, 4:] - z).square().mean(-1) + F.cross_entropy(
            pred[:, :4], cells, reduction="none"
        )
        losses += 0.05 * (pred[:, :4].softmax(-1) - offset[:, :4].softmax(-1)).square().mean(-1)
        loss = losses @ weights
        if i == 0:
            first = float(loss.detach())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
    net.eval().requires_grad_(False)
    return net, dict(first=first, final=float(loss.detach()), state=fingerprint(net))


def fingerprint(net):
    return digest(b"".join(p.detach().numpy().tobytes() for p in net.parameters()))


def validate(x, y, owners, support):
    n = len(x)
    check(
        42 <= n <= 56
        and n % 2 == 0
        and y.shape == (n, 4, 4)
        and np.isfinite(y).all()
        and owners.shape == (n,)
        and np.array_equal(np.unique(owners), np.arange(4))
        and np.array_equal(owners[::2], owners[1::2])
        and support.shape == (4, 5, 4)
        and np.isfinite(support).all()
        and (support[:, 0] > 0).all(),
        "Wrong training population",
    )
    _, _, goals, _ = vis.unpack(x)
    cmds = goals[:, -2:]
    check(np.array_equal(cmds[::2], cmds[1::2]), "Changed command")
    args, counts = np.unique(cmds[::2], axis=0, return_counts=True)
    check(len(args) == 7 and min(counts) >= 3 and max(counts) <= 4, "Insufficient command coverage")
    for g in range(4):
        held = owners == g
        check(
            len(np.unique(cmds[held], axis=0)) * 2 == held.sum()
            and len(np.unique(cmds[~held], axis=0)) == 7,
            "Missing or duplicate cell",
        )


def standard(y):
    mu = y.mean(0)
    spread = y.std(0, unbiased=False).clamp_min(0.01)
    return mu, spread, (y - mu) / spread


def command(x, y, cells, groups, seed):
    mu, sd, z = standard(y)
    held = torch.empty((len(x), 8))
    proof = []
    for g in range(4):
        omit = groups == g
        keep = ~omit
        a, b, t = standard(y[keep])
        fitted, note = original.fit(x[keep], t, cells[keep], groups[keep], seed)
        pred = fitted(x[omit])
        pred[:, 4:] = (a + pred[:, 4:] * b - mu) / sd
        held[omit] = pred
        proof.append(dict(fit=int(keep.sum()), excluded=int(omit.sum()), **note))
    prior, trace = original.fit(x, z, cells, groups, seed)
    return prior, held, trace, proof


@dataclass(frozen=True)
class Bank:
    projection: vis.Visual
    transforms: np.ndarray
    heads: tuple
    regressions: tuple


def assignments(y, basis):
    scale = basis[0]
    return torch.from_numpy(np.square((y[:, None] - basis[None, 1:]) / scale).sum(-1).argmin(-1))


def fit(x, y, owners, support):
    validate(x, y, owners, support)
    projection = vis.Visual.fit(x)
    rep = projection.encode(x)
    group = torch.tensor(owners, dtype=torch.long)
    transforms = []
    heads = []
    regs = []
    notes = []
    for k in range(4):
        target = torch.tensor(y[:, k], dtype=torch.float32)
        cells = assignments(y[:, k], support[k])
        mu, sd, z = standard(target)
        transforms.append(np.stack([mu.numpy(), sd.numpy()]))
        fold = []
        heads_k = []
        for s, seed in enumerate(SEEDS):
            v = rep[:, s]
            a = torch.from_numpy(vis.channels(v, "C")[:, :22])
            base, held, trace, folds = command(a, target, cells, group, seed)
            current = [base]
            log = dict(C=trace)
            for key in CORRECTIONS:
                feat = vis.channels(v, key.removeprefix("swap_"))
                if key.startswith("swap_"):
                    feat = vis.exchange(feat)
                child, note = correct(torch.from_numpy(feat), z, cells, group, seed, held)
                log[key] = note
                current.append(child)
            fold.append(
                dict(seed=seed, models=log, held=digest(held.numpy().tobytes()), crossfit=folds)
            )
            heads_k.append(tuple(current))
        heads.append(tuple(heads_k))
        # The design contains no seed-specific effect features. Use a single shared
        # fitted coefficient matrix per frozen reader and apply it to each prior.
        coeffs = {}
        penalties = {}
        for name in vis.FEATURES:
            d = vis.design(rep[:, 0], name)
            check(
                all(np.array_equal(d, vis.design(rep[:, s], name)) for s in (1, 2)),
                "Seed-dependent visual inputs",
            )
            coeffs[name], penalties[name] = vis.regression(d, y[:, k])
        regs.append(coeffs)
        notes.append(
            dict(
                fold=k,
                counts=torch.bincount(cells, minlength=4).tolist(),
                seeds=fold,
                penalties=penalties,
            )
        )
    return Bank(projection, np.stack(transforms), tuple(heads), tuple(regs)), notes


@torch.inference_mode()
def predict(bank, x):
    """No second image, group, class, reader target, true choice or training example is needed."""
    n = len(x)
    v = bank.projection.encode(x)
    values = np.empty((n, *vis.HISTORY), dtype="<f8")
    probs = np.empty((n, *vis.DISCRETE), dtype="<f8")
    for k, fold in enumerate(bank.heads):
        mu, sd = bank.transforms[k]
        for s, net in enumerate(fold):
            z = v[:, s]
            anchor = net[0](torch.from_numpy(vis.channels(z, "C")[:, :22]))
            for i, name in enumerate(vis.ARMS[:8]):
                pred = (
                    anchor
                    if not i
                    else anchor
                    + net[i](torch.from_numpy(vis.channels(z, name.removeprefix("swap_"))))
                )
                probs[:, k, s, i] = pred[:, :4].softmax(-1).numpy()
                values[:, k, s, i] = mu + sd * pred[:, 4:].numpy()
            for i, name in enumerate(vis.FEATURES, 8):
                values[:, k, s, i] = (
                    values[:, k, s, 0] + vis.design(z, name) @ bank.regressions[k][name]
                )
    check(
        np.isfinite(values).all()
        and np.isfinite(probs).all()
        and np.allclose(probs.sum(-1), 1.0, atol=1e-6, rtol=0),
        "Invalid grasp prediction",
    )
    return values, probs
