"""Paired release diagnostic. This module grants no qualification or family eligibility."""

from itertools import combinations, product
from collections import Counter, defaultdict
from statistics import mean
import math


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def match(observations, policy):
    if not all("xyz" in a and a["exact"] for a in observations):
        return dict(eligible=False, reason="missing observation or unverifiable command")
    xy = axis = joint = 0.0
    for a, b in combinations(observations, 2):
        xy = max(xy, math.dist(a["xyz"][:2], b["xyz"][:2]) * 1000)
        for z in (a, b):
            require(abs(sum(v * v for v in z["axis"]) - 1) < 1e-5, "Axis not normalized")
        dot = abs(sum(u * v for u, v in zip(a["axis"], b["axis"], strict=True)))
        axis = max(axis, math.degrees(math.acos(min(dot, 1.0))))
        joint = max(
            joint,
            max(abs(x - y) for x, y in zip(a["initial_joints"], b["initial_joints"], strict=True)),
        )
    return dict(
        eligible=xy <= policy["max_sensed_xy_delta_mm"]
        and axis <= policy["max_sensed_axis_delta_deg"]
        and joint <= policy["max_joint_delta"],
        xy_mm=xy,
        axis_deg=axis,
        joints=joint,
        pairs=math.comb(len(observations), 2),
    )


def cellkey(r):
    return (r["ordinal"], r["layout"], r["mode"], tuple(r["goal"]), r["repeat"])


def validate(rows, obs, cfg):
    goals = [tuple(g) for g in cfg["panel_mm"]]
    keys = set(product(range(2), ("IO", "OI"), ("free", "flat2"), goals, range(2)))
    require(
        len(rows) == len(obs) == len(keys) == len({r["slot"] for r in rows}) == 112
        and {cellkey(r) for r in rows} == keys,
        "Wrong intervention coverage",
    )
    for r, t in zip(rows, obs, strict=True):
        require(
            t["slot"] == r["slot"]
            and t["index"] == goals.index(tuple(r["goal"]))
            and r["gap"] is None
            and r["arm"] == "P1"
            and type(t["clear"]) in (bool, type(None)),
            "Substituted result",
        )


def align(rows, obs, cfg):
    validate(rows, obs, cfg)
    return [
        dict(
            parent=p,
            rack=l,
            **match(
                [
                    o
                    for r, o in zip(rows, obs, strict=True)
                    if (r["ordinal"], r["layout"]) == (p, l)
                ],
                cfg["matching"],
            )
        )
        for p, l in product(range(2), ("IO", "OI"))
    ]


def separation(pair):
    if any(not t["available"] or t["hand"]["optical"] is None for t in pair):
        return None
    h = [t["hand"]["optical"] for t in pair]
    z = [v["centre_mm"][2] for v in h]
    r = [v["sensitivity_mm"][2] for v in h]
    require(
        len(z) == 4 and all(math.isfinite(x) for x in z + r) and min(r) >= 0, "Invalid optical fit"
    )

    def sign(widths):
        hi = [a + b for a, b in zip(z, widths)]
        lo = [a - b for a, b in zip(z, widths)]
        return (
            1 if min(lo[2:]) - max(hi[:2]) >= 1.0 else -1 if min(lo[:2]) - max(hi[2:]) >= 1.0 else 0
        )

    return dict(
        z=z, radius=r, delta=mean(z[2:]) - mean(z[:2]), nominal=sign([0.0] * 4), sensitive=sign(r)
    )


def menus(rows, obs, outcomes, alignment, actions):
    require(
        len(outcomes) == len(rows) == 112 and all(type(v) in (bool, type(None)) for v in outcomes),
        "Invalid response",
    )
    allowed = {(s["parent"], s["rack"]): s["eligible"] for s in alignment}
    index = {cellkey(r): i for i, r in enumerate(rows)}
    require(len(index) == 112 and len(allowed) == 4, "Invalid paired keys")
    actions = list(map(tuple, actions))
    groups = {}
    records = []
    for p, rack, mode in product(range(2), ("IO", "OI"), ("free", "flat2")):
        group = {}
        for g in actions:
            ids = [index[p, rack, mode, g, k] for k in range(2)]
            vals = [outcomes[i] for i in ids]
            known = [v if allowed[p, rack] and obs[i]["exact"] else None for i, v in zip(ids, vals)]
            flag = (
                "win"
                if known == [True, True]
                else "loss" if known == [False, False] else "unknown" if None in known else "split"
            )
            group[g] = dict(
                action=list(g), indices=ids, raw=vals, status=flag, possible=False not in known
            )
        groups[p, rack, mode] = group
        records.append(
            dict(
                parent=p,
                rack=rack,
                mode=mode,
                actions=list(group.values()),
                winners=[list(g) for g, t in group.items() if t["status"] == "win"],
                all_failed=all(t["status"] == "loss" for t in group.values()),
            )
        )
    best = sum(bool(t["winners"]) for t in records)

    def ceiling(by):
        parts = defaultdict(list)
        for k, v in groups.items():
            parts[tuple(k[i] for i in by)].append(v)
        upper = known = 0
        table = []
        for part, cells in sorted(parts.items()):
            w = [sum(cell[g]["status"] == "win" for cell in cells) for g in actions]
            u = [sum(cell[g]["possible"] for cell in cells) for g in actions]
            upper += max(u)
            known += max(w)
            table.append(
                dict(
                    bucket=list(part),
                    known=w,
                    possible=u,
                    best_observed=[list(g) for g, s in zip(actions, w) if s == max(w) and s > 0],
                )
            )
        return dict(
            known=known, potential=upper, gap=(best - upper) / len(records), breakdown=table
        )

    tables = {
        name: ceiling(by)
        for name, by in (("constant", ()), ("rack", (1,)), ("preparation", (2,)), ("both", (1, 2)))
    }
    contrasts = []
    holds = {}
    for p, l, g in product(range(2), ("IO", "OI"), actions):
        holds[p, l, g] = (
            separation([obs[index[p, l, s, g, k]] for s in ("free", "flat2") for k in range(2)])
            if allowed[p, l]
            else None
        )
    for l, (x, y) in product(("IO", "OI"), combinations(actions, 2)):
        for a, b in ((x, y), (y, x)):
            achieved = []
            for p in range(2):
                free, flat = groups[p, l, "free"], groups[p, l, "flat2"]
                if (free[a]["status"], free[b]["status"], flat[a]["status"], flat[b]["status"]) == (
                    "win",
                    "loss",
                    "loss",
                    "win",
                ):
                    achieved.append(p)

            def witnesses(field):
                return [
                    list(g)
                    for g in (a, b)
                    if len(achieved) == 2
                    and any(
                        all(holds[p, l, g] and holds[p, l, g][field] == s for p in achieved)
                        for s in (-1, 1)
                    )
                ]

            contrasts.append(
                dict(
                    rack=l,
                    free=list(a),
                    flat2=list(b),
                    shared=achieved,
                    holds=witnesses("nominal"),
                    sensitivity=witnesses("sensitive"),
                )
            )
    return dict(
        actions=[list(g) for g in actions],
        menus=records,
        n=len(records),
        hindsight=best,
        all_failed=sum(m["all_failed"] for m in records),
        tables=tables,
        repeat_counts=dict(Counter(g["status"] for m in records for g in m["actions"])),
        directions=contrasts,
        reversals=[d for d in contrasts if len(d["shared"]) == 2],
        distances=[
            dict(parent=p, rack=l, goal=list(g), observed=v) for (p, l, g), v in holds.items()
        ],
    )


def report(rows, obs, cfg):
    alignment = align(rows, obs, cfg)
    vals = [t["clear"] for t in obs]

    def census(items):
        return dict(
            n=len(items),
            lift=sum(t["lift"] is True for t in items),
            arrived=sum(t["accepted"] for t in items),
            opening=sum(t["opening"] is True for t in items),
            sustained=sum(t["sustained"] is True for t in items),
            clear=sum(t["clear"] is True for t in items),
            unknown=sum(t["clear"] is None for t in items),
            review=dict(Counter(t["rgb"] for t in items)),
            exits=dict(Counter(t["status"] for t in items)),
        )

    return dict(
        total=census(obs),
        alignment=alignment,
        by={
            k: {
                name: census([o for r, o in zip(rows, obs) if str(r[k]) == name])
                for name in sorted({str(r[k]) for r in rows})
            }
            for k in ("mode", "layout", "ordinal", "goal")
        },
        full=menus(rows, obs, vals, alignment, cfg["panel_mm"]),
        historical=menus(rows, obs, vals, alignment, cfg["historical_mm"]),
        promotion=False,
        formal=False,
        eligible=False,
        autonomous=False,
        seat=False,
    )
