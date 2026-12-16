"""Evaluate every precommitted fold after the sensor-only calls have closed."""

from itertools import combinations
import numpy as np
from training.revision_v22.contracts import check, load, digest, publish, serial
from training.revision_v226.provenance import PRIOR
from training.revision_v226_camera.readout import signed
from .study import SOURCE, LOCK, RESULT, REPORT, PIN, bindings
from .evidence import execution
from .model import ARMS, SEEDS

SCORES = REPORT / "metrics.json"


def proper(p, y):
    known = np.isfinite(y)
    p, y = p[known], y[known]
    if not len(y):
        return dict(n=0, positive=0, brier=None, logloss=None)
    check(
        np.isin(y, (0, 1)).all() and ((p > 0) & (p < 1)).all(),
        "Non-probability or missing reference",
    )
    return dict(
        n=len(y),
        positive=int(y.sum()),
        brier=float(np.mean((p - y) ** 2)),
        logloss=float(-np.mean(np.where(y == 1, np.log(p), np.log1p(-p)))),
    )


def grade(p, y):
    return {
        k: proper(a, b)
        for k, a, b in zip(("opening", "withdrawal", "joint"), p.T, y.T, strict=True)
    }


def ranking(p, y, g):
    z = []
    for a, b in combinations(range(len(p)), 2):
        if g[a] != g[b] or y[a] == y[b]:
            continue
        d = (p[a] - p[b]) * (y[a] - y[b])
        z.append(0.5 if d == 0 else float(d > 0))
    return dict(pairs=len(z), credit=sum(z), rate=float(np.mean(z)) if z else None)


def probability(tensor):
    # Conditioning reweights ensemble members by their opening forecast.
    opening = tensor[..., 0].mean(0)
    joint = tensor.prod(-1).mean(0)
    check(((joint > 0) & (joint < opening) & (opening < 1)).all(), "Unsupported endpoint")
    return np.stack((opening, joint / opening, joint), -1)


def facts():
    r = signed(RESULT)
    src = signed(SOURCE)
    scope = signed(LOCK)
    check(
        digest(serial(src)) == PIN
        and scope["files"] == bindings()
        and scope["source"] == digest(SOURCE)
        and r["scope"] == digest(LOCK),
        "Detached experiment",
    )
    rows = src["inputs"]
    tag = {
        r["slot"]: r["layout"]
        for r in load(PRIOR / "practice.json")["rows"]
        if r["role"] == "B_old_fit"
    }
    data = []
    for k, (group, rec) in enumerate(zip(src["folds"], r["folds"], strict=True)):
        f = REPORT / f"fold-{k}.json"
        c = signed(f)
        check(
            c["state"] == rec["state"]
            and c["fold"] == k
            and c["scope"] == digest(LOCK)
            and scope["stamp"] < c["stamp"] < r["stamp"]
            and rec["commit"] == digest(f)
            and set(rec["grid"]) == set(ARMS),
            "Invalid prediction lock",
        )
        held = [rows[t] for t in group["held"]]
        y = []
        for z in held:
            _, _, a = execution(dict(slot=z["slot"], source=z["raw"]))
            check(digest(a.tobytes()) == z["event"], "Different label")
            y.append([float(a[0]), float(a[1]), float(a[1]) if a[0] else 0.0])
        layout = np.array([tag[t["slot"]] for t in held])
        check(
            len(held) == 14 and (layout == "IO").sum() == (layout == "OI").sum() == 7,
            "Unbalanced panel",
        )
        data.append((group["parent"], np.array(y), layout, rec["grid"]))
    check(len(data) == 4, "Missing parent")
    return data


def summarize(data, arm, seed=None):
    truth = []
    estimates = []
    by_parent = []
    for parent, y, layout, grid in data:
        t = np.array(grid[arm])
        check(t.shape == ((3 if arm == "neural" else 1), 14, 14, 2), "Missing arm or crossing")
        q = probability(t if seed is None else t[seed : seed + 1])
        p = q[np.arange(14), np.arange(14)]
        truth.append(y)
        estimates.append(p)
        i, j = np.nonzero((layout[:, None] == layout[None, :]) & ~np.eye(len(layout), dtype=bool))
        check(len(i) == 84, "Comparison dropped")
        s = p[i, 2]

        def swap(v):
            return dict(
                mean_change=float(abs(s - v).mean()),
                brier_vs_original_event=float(((v - y[i, 2]) ** 2).mean()),
            )

        by_parent.append(
            dict(
                parent=parent,
                **grade(p, y),
                ranking=ranking(p[:, 2], y[:, 2], layout),
                other_station=swap(q[i, j, 2]),
                other_hand=swap(q[j, i, 2]),
            )
        )

    def mean(k):
        return {key: float(np.mean([x[k][key] for x in by_parent])) for key in by_parent[0][k]}

    count = sum(r["ranking"]["pairs"] for r in by_parent)
    credit = sum(r["ranking"]["credit"] for r in by_parent)
    return dict(
        **grade(np.concatenate(estimates), np.concatenate(truth)),
        parents=by_parent,
        same_rack_ranking=dict(pairs=count, credit=credit, rate=credit / count if count else None),
        other_station=mean("other_station"),
        other_hand=mean("other_hand"),
    )


def audit():
    data = facts()
    stats = {arm: summarize(data, arm) for arm in ARMS}
    check(
        stats["hand"]["other_station"]["mean_change"]
        == stats["station"]["other_hand"]["mean_change"]
        == 0,
        "Failed isolation control",
    )
    comparative = {}
    for arm in ("bilinear", "neural"):
        v = stats[arm]
        comparative[arm] = {}
        for rival in ("hand", "station", "additive"):
            comparison = [
                x["joint"]["brier"] - a["joint"]["brier"]
                for x, a in zip(stats[rival]["parents"], v["parents"], strict=True)
            ]
            comparative[arm][rival] = dict(gain=comparison, positive=sum(i > 0 for i in comparison))
    return dict(
        endpoint="opening and conditional withdrawal",
        fresh_evaluation=False,
        roles=["B_old_fit"],
        scope=digest(LOCK),
        predictions=digest(RESULT),
        arms=stats,
        interactions=comparative,
        individual={str(k): summarize(data, "neural", i) for i, k in enumerate(SEEDS)},
    )


if __name__ == "__main__":
    outcome = audit()
    publish(SCORES, outcome)
    for a, x in outcome["arms"].items():
        print(
            a,
            "Brier",
            round(x["joint"]["brier"], 5),
            "logloss",
            round(x["joint"]["logloss"], 4),
            "rank",
            x["same_rack_ranking"],
            "swaps",
            *[round(x[q]["mean_change"], 6) for q in ("other_station", "other_hand")],
        )
    print(outcome["interactions"])
