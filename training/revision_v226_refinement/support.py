"""Conditional medoids in the old four-dimensional reader, never fabricated eight-dimensional codes."""

import torch
from training.revision_v2.contracts import check, digest
from training.revision_v22.archive import medoids
from training.revision_v226_transfer.pickup import support, targets, hand_arrays, group_indices
from training.revision_v226_transfer.reader import decode_hand


def nearest(codes, scale, centres):
    dist = torch.cdist(
        codes.double() / scale.double(),
        centres.double() / scale.double(),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    return dist.min(-1)


def labels(codes, info):
    base = info["original"]
    group = targets(codes, base)
    scale = torch.tensor(base["scale"])
    pairs = torch.tensor(info["representatives"])
    mask = torch.tensor(info["valid"], dtype=torch.bool)
    d = ((codes[:, None].double() - pairs[group].double()) / scale.double()).norm(dim=-1)
    v, k = d.masked_fill(~mask[group], torch.inf).min(1)
    return group, k, v


def nested(basis, owners, fit, groups):
    check(
        basis.shape == (42, 4)
        and fit.shape == (28, 4)
        and basis.dtype == fit.dtype == torch.float32
        and torch.isfinite(basis).all()
        and torch.isfinite(fit).all(),
        "Invalid reader output",
    )
    original = support(basis, owners)
    check(original["eligible"], "Unusable K=0")
    scale = torch.tensor(original["scale"])
    _, allocation = medoids(basis / scale, 4)
    check(torch.equal(allocation, targets(basis, original)), "Unstable original medoid membership")
    coarse = targets(fit, original)
    proposed = []
    indices = []
    for j in range(4):
        rows = torch.where(allocation == j)[0]
        train = torch.where(coarse == j)[0]
        ix = int(original["indices"][j])
        keep = [ix, ix]
        log = dict(
            group=j,
            old_count=len(rows),
            fit_count=len(train),
            split=False,
            reason="single_distinct_code",
        )
        if len(torch.unique(basis[rows], dim=0)) >= 2:
            chosen, assigned = medoids(basis[rows] / scale, 2)
            pair = rows[chosen]
            _, dest = nearest(fit[train], scale, basis[pair])

            def counts(tags, people):
                return [int(people[tags == k].unique().numel()) for k in range(2)]

            a = counts(assigned, owners[rows])
            b = counts(dest, groups[train])
            log.update(
                candidates=pair.tolist(),
                archive_parents=a,
                fit_parents=b,
                archive_counts=torch.bincount(assigned, minlength=2).tolist(),
                fit_counts=torch.bincount(dest, minlength=2).tolist(),
            )
            if min(a + b) >= 2:
                keep = pair.tolist()
                log.update(split=True, reason="supported")
            else:
                log["reason"] = (
                    "insufficient_archive_parents" if min(a) < 2 else "insufficient_fit_parents"
                )
        proposed.append(log)
        indices.append(keep)
    info = dict(
        original=original,
        indices=indices,
        valid=[[True, s["split"]] for s in proposed],
        representatives=basis[torch.tensor(indices)].tolist(),
        checks=proposed,
        basis_digest=digest(basis.numpy().tobytes()),
        fit_digest=digest(fit.numpy().tobytes()),
    )
    j, k, d = labels(fit, info)
    check(torch.equal(j, coarse), "Changed coarse category")
    info["radius"] = [float(d[j == g].max()) if (j == g).any() else None for g in range(4)]
    info["training_counts"] = torch.bincount(j * 2 + k, minlength=8).reshape(4, 2).tolist()
    info["training_groups"] = j.tolist()
    info["training_targets"] = k.tolist()
    return info


def decode(parts):
    hand, archive, owners, train, groups, _, survived = parts
    check(survived == bytes([1]) * 28, "Changed original pickup coverage")
    read = decode_hand(hand)
    a = torch.tensor(read(hand_arrays(archive, 42)), dtype=torch.float32)
    b = torch.tensor(read(hand_arrays(train, 28)), dtype=torch.float32)
    return nested(a, group_indices(owners, 42, 3), b, group_indices(groups, 28, 4))
