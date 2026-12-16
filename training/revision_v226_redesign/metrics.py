"""Predeclared paired grip errors. Only factual hands supply scores."""

from collections import Counter, defaultdict
import numpy as np
from training.revision_v22.contracts import check, digest, load, serial
from training.revision_v226_camera.readout import signed
from training.revision_v226_support import results as prior
from . import (
    protocol as host,
    evaluate as test,
    lineage,
    registration as reg,
    visual as vis,
    inputs,
)

FILE = reg.REPORT / "results.json"
NAMES = (*vis.ARMS, "mean", "old_command", "old_combined", "old_coarse", "old_refined")


def factorial(free, balanced):
    # All contrasts report lower loss as a positive improvement.
    out = {}
    for title, a, c in (
        ("visual", "G", "P"),
        ("height_G", "G", "GZ"),
        ("height_P", "P", "PZ"),
        ("joint", "G", "PZ"),
        ("paired_visual", "diff_G", "diff_P"),
        ("paired_joint", "diff_G", "diff_PZ"),
    ):
        x = free[a] - free[c]
        y = balanced[a] - balanced[c]
        out[title] = dict(free=x, balanced=y, interaction=y - x, full=free[a] - balanced[c])
    out["balance"] = {name: free[name] - balanced[name] for name in NAMES}
    out["against_command"] = {
        k: {name: m["C"] - m[name] for name in NAMES} for k, m in zip(host.DIETS, (free, balanced))
    }
    out["head"] = {
        k: {name: m[name] - m["diff_" + name] for name in vis.FEATURES}
        for k, m in zip(host.DIETS, (free, balanced))
    }
    return out


def scores(prediction, target):
    # axes n, diet, reader, seed, arm, coordinate. Never average across reader spaces.
    n = len(target)
    check(
        prediction.shape == (n, 2, 4, 3, len(NAMES), 4)
        and target.shape == (n, 4, 4)
        and np.isfinite(prediction).all()
        and np.isfinite(target).all(),
        "Wrong prediction axes",
    )
    ensemble = ((prediction.mean(3) - target[:, None, :, None, :]) ** 2).mean(-1)
    members = ((prediction - target[:, None, :, None, None, :]) ** 2).mean(-1)
    return ensemble, members


def panel(values, ids, parents, members=None):
    if not ids:
        return dict(n=0, parents=0, arms=None)
    which = sorted({parents[i] for i in ids})

    def balanced(data):
        return np.mean([data[[i for i in ids if parents[i] == p]].mean(0) for p in which], 0)

    avg = balanced(values)
    arms = {
        name: dict(zip(NAMES, z.mean(0).tolist())) for name, z in zip(host.DIETS, avg, strict=True)
    }
    ans = dict(n=len(ids), parents=len(which), arms=arms, effects=factorial(*arms.values()))
    if members is not None:
        ans.update(
            by_reader=avg.tolist(),
            unaveraged=balanced(members).tolist(),
            mean_per_attempt=values[ids].mean((0, 2)).tolist(),
        )
    return ans


def summarize(z, y, rows):
    if not len(rows):
        return dict(total=dict(n=0, parents=0, arms=None))
    errors, individual = scores(np.stack(z), np.stack(y))
    owners = [r["ordinal"] for r in rows]
    all_ids = list(range(len(rows)))
    report = dict(total=panel(errors, all_ids, owners, individual), records=errors.mean(2).tolist())
    for tag in ("ordinal", "layout", "goal", "mode"):
        if tag not in rows[0]:
            continue
        result = defaultdict(list)
        for i, r in enumerate(rows):
            result[str(r[tag])].append(i)
        report[tag] = {k: panel(errors, ids, owners) for k, ids in sorted(result.items())}
    return report


def means():
    obs = signed(host.HANDS)["records"]
    idx = signed(host.PACKETS)["cohorts"]
    return np.stack(
        [
            [
                np.mean([obs[i]["code"] for i in idx[d]["indices"] if obs[i]["index"] == j], axis=0)
                for j in range(7)
            ]
            for d in host.DIETS
        ]
    )


def matching(a, b, cfg):
    xy = float(np.linalg.norm(np.subtract(a["xyz"][:2], b["xyz"][:2])) * 1000)
    angle = float(np.degrees(np.arccos(np.clip(abs(np.dot(a["axis"], b["axis"])), 0.0, 1.0))))
    joints = float(np.max(abs(np.subtract(a["initial_joints"], b["initial_joints"]))))
    ok = (
        xy <= cfg["max_sensed_xy_delta_mm"]
        and angle <= cfg["max_sensed_axis_delta_deg"]
        and joints <= cfg["max_joint_delta"]
    )
    return dict(xy=xy, angle=angle, joints=joints, matched=ok)


def cohort(rows, obs):
    def one(ids):
        return dict(
            n=len(ids),
            **{
                k: sum(bool(obs[i][k]) for i in ids)
                for k in ("exact", "lift", "carry", "accepted", "available")
            },
            status=dict(Counter(obs[i]["status"] for i in ids))
        )

    return dict(
        total=one(range(len(rows))),
        **{
            key: {
                v: one([i for i, r in enumerate(rows) if str(r[key]) == v])
                for v in sorted({str(r[key]) for r in rows})
            }
            for key in ("ordinal", "layout", "mode", "goal")
        }
    )


def append_controls(y, command, legacy):
    check(
        y.shape == (2, *vis.HISTORY)
        and command.shape == (2, 4, 4)
        and legacy.shape == (4, 3, 4, 4),
        "Control axes",
    )
    mean = np.broadcast_to(command[:, :, None, None, :], (2, 4, 3, 1, 4))
    return np.concatenate((y, mean, np.broadcast_to(legacy, (2, *legacy.shape))), axis=3)


def categorical(laws, targets):
    # Frozen dictionary in the old reader, per reader and before any transfer labels.
    basis = inputs.dictionary()
    labels = (
        np.square((np.asarray(targets)[:, :, None] - basis[None, :, 1:]) / basis[None, :, :1])
        .sum(-1)
        .argmin(-1)
    )
    truth = np.eye(4)[labels][:, None, :, None, :]
    p = np.stack(laws).mean(3)
    check(p.shape == (len(targets), 2, 4, 8, 4), "Coarse prediction axes")
    return dict(
        labels=labels.tolist(),
        counts=[np.bincount(q, minlength=4).tolist() for q in labels.T],
        brier=np.square(p - truth).sum(-1).mean((0, 2)).tolist(),
        arm_order=list(vis.ARMS[:8]),
    )


def audit():
    source, _ = host.slots(lineage.FIT)
    rows, book = host.slots(lineage.TEST)
    pre, pred, (codes, laws, prior) = test.locked(rows)
    obs = test.observed(rows)
    cmd = means()
    cfg = reg.config()
    values = {}
    y = {}
    discrete = []
    support = {}
    for i, (r, o, q) in enumerate(zip(rows, obs, pred["entries"], strict=True)):
        check(
            r["role"] == lineage.TEST
            and o["source"] == book.sources[r["slot"]].payload
            and o["index"] == cfg["panel_mm"].index(r["goal"]),
            "Changed arm label",
        )
        k = r["ordinal"], r["layout"], o["index"], r["mode"]
        check(k not in support, "Duplicate branch")
        support[k] = i
        if not o["available"]:
            continue
        j = o["index"]
        check(
            q["usable"] and o["accepted"] and o["exact"] and o["goal"] == q["goals"][j],
            "Missing usable label",
        )
        u = q["position"]
        values[i] = append_controls(codes[u, :, j], cmd[:, j], prior[u, j])
        y[i] = np.asarray(o["code"])
        discrete.append(laws[u, :, j])
    check(len(support) == 112 and len(values) > 0, "No coverage")
    quality = summarize(list(values.values()), list(y.values()), [rows[i] for i in values])
    contrasts = []
    paired = []
    delta = []
    matches = []
    for (g, l, j, f), i in sorted(support.items()):
        if f != "free":
            continue
        n = support[g, l, j, "flat2"]
        item = dict(
            free=i,
            flat2=n,
            parent=g,
            layout=l,
            command=j,
            matched=False,
            available=i in values and n in values,
        )
        if item["available"]:
            item.update(matching(obs[i], obs[n], cfg["matching"]))
        if item["matched"]:
            dp = values[n] - values[i]
            check(
                not np.any(dp[:, :, :, [0, len(vis.ARMS), len(vis.ARMS) + 1]]),
                "Action-only features changed with setup",
            )
            contrasts.append(dp)
            delta.append(y[n] - y[i])
            paired.append(dict(ordinal=g, layout=l, goal=rows[i]["goal"]))
        matches.append(item)
    check(len(matches) == 56, "Missing paired assignment")
    packet = signed(host.PACKETS)
    return dict(
        scope=digest(host.FIT),
        test=digest(test.POST),
        predictions=digest(test.PRED),
        names=list(NAMES),
        diets=list(host.DIETS),
        training=cohort(source, signed(host.HANDS)["records"]),
        transfer=cohort(rows, obs),
        train_counts={k: t["size"] for k, t in packet["cohorts"].items()},
        interrupted=signed(lineage.LINE)["interrupted"],
        factual_ids=list(values),
        primary=quality,
        pairs=matches,
        paired=summarize(contrasts, delta, paired),
        cells=categorical(discrete, list(y.values())),
        placements=0,
        autonomous_credit=False,
        promotion=False,
        training_updates="forecast only",
    )


def run(replay=False):
    data = audit()
    host.write(FILE, dict(results=data), signed(test.POST)["stamp"], replay)
    print("Practice", data["training"]["total"], "fresh", data["transfer"]["total"], flush=True)
    for comparison in ("primary", "paired"):
        x = data[comparison]["total"]
        print(comparison, x["n"], x["arms"], flush=True)
