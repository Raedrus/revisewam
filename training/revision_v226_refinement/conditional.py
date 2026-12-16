"""Fit a conditional tilt. The trained predictor cannot read the coarse law, station, or release labels."""

import torch
from torch import nn
from training.revision_v2.contracts import check, digest
from training.revision_v22.revision import tilt
from training.revision_v226_transfer.forecast import SEEDS, Standard
from training.revision_v226_transfer.pickup import decode_starts, decode_fit, group_indices

ARMS = ("uniform", "command", "prior", "restricted", "vision", "shuffled", "scene")


def network(seed, delta=False):
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(22, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 8)
    )
    if delta:
        nn.init.zeros_(model[-1].weight)
        nn.init.zeros_(model[-1].bias)
    return model


def select(x, arm):
    check(arm in ARMS and x.shape[-1] == 22, "Undeclared conditional inputs")
    # Same order as I-06. Command, masked image, localized goal, four prior effect
    # coordinates and the remaining eight combined-effect coordinates.
    out = x.clone()
    if arm == "command":
        out[..., 2:] = 0.0
    elif arm in ("prior", "restricted"):
        out[..., 2:10] = 0.0
        out[..., 14:] = 0.0
    elif arm == "vision":
        out[..., 14:] = 0.0
    return out


def exchange(x, groups):
    result = x.clone()
    for cmd in x[:, :2].unique(dim=0):
        rows = torch.where((x[:, :2] == cmd).all(1))[0]
        rows = rows[groups[rows].argsort()]
        check(
            len(rows) == 4 and len(groups[rows].unique()) == 4,
            "No exact-command cross-parent shuffle",
        )
        other = rows.roll(-1)
        result[rows, 2:10] = x[other, 2:10]
        result[rows, 14:] = x[other, 14:]
    check(torch.equal(select(x, "prior"), select(result, "prior")), "Prior changed during exchange")
    return result


def apply(net, x, valid, prior=None):
    pred = net(x).reshape(len(x), 4, 2)
    if prior is None:
        return pred.masked_fill(~valid, -torch.inf).softmax(-1)
    check(
        not prior.requires_grad and torch.equal(prior > 0, valid.expand_as(prior)),
        "Unstable support",
    )
    # Singleton probabilities remain exactly one. Only conditional weights can change.
    return tilt(prior, pred)


def fit(x, valid, coarse, sub, groups, seed, prior=None):
    adjustment = prior is not None
    model = network(seed, adjustment)
    if adjustment:
        check(torch.equal(apply(model, x, valid, prior), prior), "Non-neutral initialization")
    optim = torch.optim.AdamW(
        model.parameters(), lr=0.001 if adjustment else 0.002, weight_decay=0.01, foreach=False
    )
    weights = torch.zeros(len(x))
    for owner in groups.unique():
        use = groups == owner
        weights[use] = 1.0 / use.sum()
    weights /= weights.sum()
    ii = torch.arange(len(x))
    for step in range(120):
        optim.zero_grad(set_to_none=True)
        law = apply(model, x, valid, prior)
        p = law[ii, coarse, sub]
        check((p > 0).all(), "Unsupported observed target")
        loss = -p.log()
        if adjustment:
            loss = loss + 0.05 * (law - prior).square().mean((1, 2))
        cost = loss @ weights
        if step == 0:
            first = float(cost.detach())
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
    model.eval().requires_grad_(False)
    return model, dict(
        start=first,
        final=float(cost.detach()),
        sha=digest(b"".join(p.numpy().tobytes() for p in model.parameters())),
    )


def learn(train, info, owners):
    groups = group_indices(owners, 28, 4)
    valid = torch.tensor(info["valid"], dtype=torch.bool)
    j = torch.tensor(info["training_groups"])
    k = torch.tensor(info["training_targets"])
    views = decode_fit(train)
    normal = Standard.fit(*views)
    all_x = normal.apply(*views)[:, :, -1]
    params = []
    log = []
    for t, seed in enumerate(SEEDS):
        x = all_x[:, t]
        held = torch.empty((28, 4, 2))
        proof = {}
        for g in range(4):
            test = groups == g
            keep = ~test
            # Train and normalize the prior on the other three parents only.
            local = Standard.fit(*(a[keep.numpy()] for a in views))
            local_x = select(local.apply(*views)[:, t, -1], "prior")
            model, note = fit(local_x[keep], valid, j[keep], k[keep], groups[keep], seed)
            held[test] = apply(model, local_x[test], valid)
            proof[str(g)] = dict(note, train=int(keep.sum()), excluded=int(test.sum()))
        nets = {}
        for arm in ARMS[1:]:
            xx = exchange(x, groups) if arm == "shuffled" else select(x, arm)
            nets[arm], proof[arm] = fit(
                xx, valid, j, k, groups, seed, None if arm in ("command", "prior") else held
            )
        params.append(nets)
        log.append(dict(seed=seed, reproduction=proof, prior_oof=digest(held.numpy().tobytes())))
    return (normal, valid, params), log


@torch.inference_mode()
def predict(state, query):
    normal, valid, nets = state
    x = normal.apply(*decode_starts(query))[:, :, -1]
    out = []
    for i, net in enumerate(nets):
        v = x[:, i]
        uniform = valid.float() / valid.sum(1, keepdim=True)
        prior = apply(net["prior"], select(v, "prior"), valid)
        predictions = [
            uniform.expand_as(prior),
            apply(net["command"], select(v, "command"), valid),
            prior,
        ]
        for arm in ARMS[3:]:
            predictions.append(apply(net[arm], select(v, arm), valid, prior))
        out.append(torch.stack(predictions))
    p = torch.stack(out).reshape(3, len(ARMS), 42, 7, 4, 2)
    check(
        torch.equal(p > 0, valid.expand_as(p))
        and torch.allclose(p.sum(-1), torch.ones_like(p[..., 0]), rtol=0, atol=1e-6),
        "Mass or support drift",
    )
    return p
