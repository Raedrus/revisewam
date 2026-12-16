"""Host-only C0 analysis. No training, automatic promotion, or opportunity credit for unknowns."""

from collections import Counter, defaultdict
from itertools import combinations, product
from statistics import mean
import math
from training.revision_v226_contrast.contrast import match, cellkey, require
from sim.revisewam_v23.carrier import TRACKS, FEEDS

PAIRS = tuple(combinations(FEEDS, 2))
PARENTS = range(2)
REPS = range(2)


def validate(rows, obs, cfg):
    panel = list(map(tuple, cfg["panel_mm"]))
    keys = set(product(PARENTS, TRACKS, FEEDS, panel, REPS))
    require(
        len(rows) == len(obs) == len(keys) == len({r["slot"] for r in rows}) == 168
        and {cellkey(r) for r in rows} == keys,
        "Missing or duplicated exposure",
    )
    for r, t in zip(rows, obs, strict=True):
        require(
            r["slot"] == t["slot"]
            and t["index"] == panel.index(tuple(r["goal"]))
            and FEEDS[r["mode"]] == r["gap"]
            and r["arm"] == "P1"
            and type(t["clear"]) in (bool, type(None)),
            "Changed observation",
        )


def align(rows, obs, cfg):
    validate(rows, obs, cfg)
    return [
        dict(
            parent=p,
            rack=l,
            **match(
                [
                    t
                    for r, t in zip(rows, obs, strict=True)
                    if r["ordinal"] == p and r["layout"] == l
                ],
                cfg["matching"],
            )
        )
        for p, l in product(PARENTS, TRACKS)
    ]


def separation(trials):
    """Compare repeat ranges along the hand's longitudinal axis, without imputation."""
    if any(not t["available"] or t["hand"]["optical"] is None for t in trials):
        return None
    x = [t["hand"]["optical"]["centre_mm"][0] for t in trials]
    r = [t["hand"]["optical"]["sensitivity_mm"][0] for t in trials]
    require(len(x) == 4 and all(math.isfinite(w) for w in x + r) and min(r) >= 0, "Invalid shape")

    def gap(width):
        lo = [a - b for a, b in zip(x, width, strict=True)]
        hi = [a + b for a, b in zip(x, width, strict=True)]
        return (
            1 if min(lo[2:]) - max(hi[:2]) >= 1.0 else -1 if min(lo[:2]) - max(hi[2:]) >= 1.0 else 0
        )

    return dict(
        x=x, radius=r, delta=mean(x[2:]) - mean(x[:2]), nominal=gap([0.0] * 4), sensitive=gap(r)
    )


def tables(groups, actions):
    best = sum(any(t["status"] == "win" for t in menu.values()) for menu in groups.values())

    def ceiling(bucket):
        partitions = defaultdict(list)
        for (p, l, f), menu in groups.items():
            partitions[bucket(l, f)].append(menu)
        upper = known = 0
        detail = []
        for key, sub in sorted(partitions.items()):
            wins = [sum(menu[g]["status"] == "win" for menu in sub) for g in actions]
            possible = [sum(menu[g]["possible"] for menu in sub) for g in actions]
            upper += max(possible)
            known += max(wins)
            detail.append(
                dict(
                    bucket=list(key),
                    known=wins,
                    possible=possible,
                    best_observed=[
                        list(g) for g, v in zip(actions, wins) if v == max(wins) and v > 0
                    ],
                )
            )
        return dict(
            known=known, potential=upper, gap=(best - upper) / len(groups), breakdown=detail
        )

    return best, dict(
        constant=ceiling(lambda l, f: ()),
        rack=ceiling(lambda l, f: (l,)),
        preparation=ceiling(lambda l, f: (f,)),
        presence=ceiling(lambda l, f: (l, f != "open")),
        both=ceiling(lambda l, f: (l, f)),
    )


def paired(groups, index, allowed, obs, actions, a, b):
    # Each action pair is evaluated both ways. All endpoints have already been locked.
    holds = {}
    counts = Counter()
    for p, l, g in product(PARENTS, TRACKS, actions):
        targets = [obs[index[p, l, f, g, i]] for f in (a, b) for i in REPS]
        holds[p, l, g] = separation(targets) if allowed[p, l] else None
        for k in REPS:
            left = groups[p, l, a][g]["reliable"][k]
            right = groups[p, l, b][g]["reliable"][k]
            key = (
                "unknown"
                if left is None or right is None
                else (
                    ("positive" if left else "negative")
                    if left == right
                    else "lost" if left else "gained"
                )
            )
            counts[key] += 1
    directions = []
    for l, (x, y) in product(TRACKS, combinations(actions, 2)):
        for ga, gb in ((x, y), (y, x)):
            shared = []
            arrivals = []
            for p in PARENTS:
                g0, g1 = groups[p, l, a], groups[p, l, b]
                if tuple(v["status"] for v in (g0[ga], g0[gb], g1[ga], g1[gb])) != (
                    "win",
                    "loss",
                    "loss",
                    "win",
                ):
                    continue
                shared.append(p)
                if all(
                    obs[index[p, l, f, g, k]]["accepted"] is True
                    for f, g, k in product((a, b), (ga, gb), REPS)
                ):
                    arrivals.append(p)

            def witnesses(field):
                return [
                    list(g)
                    for g in (ga, gb)
                    if len(arrivals) == 2
                    and any(
                        all(holds[p, l, g] and holds[p, l, g][field] == sign for p in PARENTS)
                        for sign in (-1, 1)
                    )
                ]

            directions.append(
                dict(
                    rack=l,
                    first=list(ga),
                    second=list(gb),
                    shared=shared,
                    arrivals=arrivals,
                    nominal=witnesses("nominal"),
                    sensitivity=witnesses("sensitive"),
                )
            )
    return dict(
        feeds=[a, b],
        outcome_changes=dict(counts),
        directions=directions,
        reversals=[q for q in directions if len(q["shared"]) == 2],
        witnessed=[q for q in directions if q["sensitivity"]],
        distances=[
            dict(parent=p, rack=l, goal=list(g), observed=v) for (p, l, g), v in holds.items()
        ],
    )


def menus(rows, obs, outcomes, alignment, actions):
    require(
        len(outcomes) == len(rows) == len(obs) == 168
        and all(type(v) in (bool, type(None)) for v in outcomes),
        "Invalid response",
    )
    allowed = {(q["parent"], q["rack"]): q["eligible"] for q in alignment}
    index = {cellkey(r): i for i, r in enumerate(rows)}
    require(len(index) == 168 and len(allowed) == 4, "Unsupported cells")
    actions = list(map(tuple, actions))
    groups = {}
    records = []
    for p, l, mode in product(PARENTS, TRACKS, FEEDS):
        menu = {}
        for g in actions:
            ids = [index[p, l, mode, g, k] for k in REPS]
            vals = [outcomes[i] for i in ids]
            known = [outcomes[i] if allowed[p, l] and obs[i]["exact"] else None for i in ids]
            status = (
                "win"
                if known == [True, True]
                else "loss" if known == [False, False] else "unknown" if None in known else "split"
            )
            menu[g] = dict(
                action=list(g),
                indices=ids,
                raw=vals,
                reliable=known,
                status=status,
                possible=False not in known,
            )
        groups[p, l, mode] = menu
        records.append(
            dict(
                parent=p,
                rack=l,
                mode=mode,
                actions=list(menu.values()),
                winners=[list(g) for g, t in menu.items() if t["status"] == "win"],
                all_failed=all(t["status"] == "loss" for t in menu.values()),
            )
        )
    best, baselines = tables(groups, actions)
    contrasts = {a + "_" + b: paired(groups, index, allowed, obs, actions, a, b) for a, b in PAIRS}
    return dict(
        n=len(records),
        actions=[list(a) for a in actions],
        menus=records,
        all_failed=sum(t["all_failed"] for t in records),
        hindsight=best,
        tables=baselines,
        repeat_counts=dict(Counter(t["status"] for m in records for t in m["actions"])),
        contrasts=contrasts,
    )


def report(rows, obs, cfg):
    matching = align(rows, obs, cfg)
    vals = [t["clear"] for t in obs]
    full = menus(rows, obs, vals, matching, cfg["panel_mm"])

    def count(items):
        return dict(
            n=len(items),
            lift=sum(t["lift"] is True for t in items),
            arrived=sum(t["accepted"] is True for t in items),
            opening=sum(t["opening"] is True for t in items),
            sustained=sum(t["sustained"] is True for t in items),
            clear=sum(t["clear"] is True for t in items),
            unknown=sum(t["clear"] is None for t in items),
            review=dict(Counter(t["rgb"] for t in items)),
            exits=dict(Counter(t["status"] for t in items)),
        )

    gates = dict(
        known=all(v is not None for v in vals),
        matched=all(v["eligible"] for v in matching),
        primary_hold_reversal=bool(full["contrasts"]["open_g16"]["witnessed"]),
        beyond_carrier=full["tables"]["rack"]["gap"] >= 0.15,
        beyond_table=full["tables"]["both"]["gap"] > 0,
    )
    return dict(
        total=count(obs),
        alignment=matching,
        by={
            k: {
                v: count([o for r, o in zip(rows, obs, strict=True) if str(r[k]) == v])
                for v in sorted({str(r[k]) for r in rows})
            }
            for k in ("mode", "layout", "ordinal", "goal")
        },
        full=full,
        historical=menus(rows, obs, vals, matching, cfg["historical_mm"]),
        gates=gates,
        sensor_requirements_met=all(gates.values()),
        formal=False,
        eligible=False,
        autonomous=False,
        promotion=False,
        seat=False,
    )
