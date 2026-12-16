"""Score next-hand distributions only on the recorded branch, after all reset calls are locked."""

import numpy as np
import torch
from training.revision_v22.contracts import check, digest, publish
from training.revision_v226_transfer import after, pairs, protocol as old
from . import study, scoring, menus, support
from .conditional import ARMS

FILE = study.REPORT / "grips.json"


def loss(p, k):
    check(
        p.shape[-1] == 2
        and p.shape[-2] == len(k)
        and ((0 <= p) & (p <= 1)).all()
        and np.allclose(p.sum(-1), 1.0, rtol=0, atol=1e-6),
        "Malformed child forecast",
    )
    probability = p / p.sum(-1, keepdims=True)
    actual = probability[..., np.arange(len(k)), k]
    check((actual > 0).all(), "Unsupported observed state")
    return -np.log(actual), np.square(1.0 - actual)


def summary(nll, brier, idx):
    if not np.any(idx):
        return dict(n=0, nll=None, brier=None)
    return dict(n=int(idx.sum()), nll=float(nll[idx].mean()), brier=float(brier[idx].mean()))


def audit():
    torch.set_num_threads(1)
    rows, record, prev = scoring.read()
    _, replay = after.locked()
    actions = scoring.actions(rows)
    ii = np.arange(len(rows))
    folds = []
    for k, (codes, measured, _) in enumerate(replay):
        p, r, q, q0, mask, s = menus.fold(k, record["responses"][k], prev)
        info, _ = study.get(k)
        h = torch.tensor(codes[14:].copy(), dtype=torch.float32)
        group, child, dist = support.labels(h, info)
        j, a = group.numpy(), child.numpy()
        split = mask[j, 1]
        radius = np.array([info["radius"][g] if info["radius"][g] is not None else -1.0 for g in j])
        far = dist.numpy() > radius
        z = r[:, :, ii, actions, j, :]
        nll, brier = loss(z, a)
        ensemble = z.mean(0)
        mean_nll, mean_brier = loss(ensemble, a)
        by_method = {}
        for m, arm in enumerate(ARMS):

            def part(idx):
                return summary(mean_nll[m], mean_brier[m], idx)

            by_method[arm] = dict(
                all=part(np.ones(42, dtype=bool)),
                split=part(split),
                per_seed=[summary(nll[u, m], brier[u, m], split) for u in range(3)],
                command=[part(split & (actions == ix)) for ix in range(7)],
                by_parent=[
                    part(split & np.array([r["parent"] == parent for r in rows]))
                    for parent in sorted({r["parent"] for r in rows})
                ],
            )

        def quality(values):
            return {h: pairs.quality(values[o].mean(0), rows) for o, h in enumerate(menus.HEADS)}

        raw = measured[menus.HEADS_I, :, 14:, 14:, :].prod(-1)
        full = np.diagonal(raw, axis1=-2, axis2=-1)
        coarse = np.take_along_axis(q0, j[None, None, :, None], -1)[..., 0]
        fine = np.take_along_axis(q.reshape(2, 3, 42, 8), (j * 2 + a)[None, None, :, None], -1)[
            ..., 0
        ]
        changed = [
            (i, l) for i, l in pairs.group(rows, "repeats") if rows[i]["joint"] != rows[l]["joint"]
        ]
        distinctions = [
            dict(
                i=i,
                j=l,
                coarse_changed=bool(j[i] != j[l]),
                child_changed=bool(a[i] != a[l]),
                groups=[int(j[i]), int(j[l])],
                children=[int(a[i]), int(a[l])],
                training_radius_exceeded=bool(far[i] or far[l]),
            )
            for i, l in changed
        ]
        folds.append(
            dict(
                fold=k,
                all=42,
                split=int(split.sum()),
                outside=int(far.sum()),
                outside_split=int((split & far).sum()),
                repeated=distinctions,
                coarse=j.tolist(),
                children=a.tolist(),
                distance=dist.tolist(),
                methods=by_method,
                measured=quality(full),
                parent=quality(coarse),
                refined=quality(fine),
                observed=np.stack((full, coarse, fine)).tolist(),
            )
        )
    all_codes = np.asarray([v.pop("observed") for v in folds])
    values = all_codes.mean((0, 3))
    measured = {
        key: {head: pairs.quality(values[q, b], rows) for b, head in enumerate(menus.HEADS)}
        for q, key in enumerate(("measured", "parent", "refined"))
    }
    total = sum(x["split"] for x in folds)

    def macro(m, key):
        scores = [v["methods"][m]["split"] for v in folds]
        return (sum(x[key] * x["n"] for x in scores if x["n"]) / total) if total else None

    return dict(
        locked=digest(menus.RESULT),
        replay=digest(after.POST),
        folds=folds,
        split_assignments=total,
        fold_observations=len(rows) * len(folds),
        split_counts=[sum(x["split"] for x in study.get(k)[0]["checks"]) for k in range(4)],
        split_nll={k: macro(k, "nll") for k in ARMS},
        split_brier={k: macro(k, "brier") for k in ARMS},
        nearest_response=measured,
    )


if __name__ == "__main__":
    data = audit()
    publish(FILE, data)
    print("Conditional NLL", data["split_nll"], data["split_assignments"])
    for s in data["folds"]:
        print(s["fold"], s["outside"], [(r["groups"], r["child_changed"]) for r in s["repeated"]])
    print({k: v["bilinear"]["brier"] for k, v in data["nearest_response"].items()})
