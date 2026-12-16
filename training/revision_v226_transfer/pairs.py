"""Matched sensor differences. Use each measurement twice with swapped station directions."""

from itertools import combinations, product
from collections import Counter
import math
import numpy as np
from training.revision_v22.contracts import check
from .protocol import GOALS


def population(rows, split=0):
    return (
        list(product(range(split), range(split, len(rows))))
        if split
        else list(combinations(range(len(rows)), 2))
    )


def group(rows, kind, split=0):
    output = []
    for i, j in population(rows, split):
        a, b = rows[i], rows[j]
        same = a["parent"] == b["parent"]
        same_goal = a["goal"] == b["goal"]
        same_layout = a["layout"] == b["layout"]
        if kind == "repeats":
            take = not same and same_goal and same_layout
        elif kind == "across":
            take = same and not same_goal and same_layout
        elif kind == "racks":
            take = same and same_goal and not same_layout
        else:
            raise ValueError("Unexpected contrast")
        if take:
            output.append((i, j))
    return output


def credit(g):
    return float(int(g > 0) + 0.5 * int(g == 0))


def swap(grid, i, j):
    a, b, c, d = map(float, (grid[i, i], grid[i, j], grid[j, i], grid[j, j]))
    left = a - c
    right = b - d
    hold = (left + right) / 2
    context = ((a - b) + (c - d)) / 2
    check(abs((a - d) - hold - context) < 1e-13, "Crossing error")
    return dict(
        factual=a - d, common_station=hold, common_hand=context, station_i=left, station_j=right
    )


def matched(rows, grid, keys, endpoint="joint", detail=False):
    check(
        grid.shape == (len(rows), len(rows))
        and np.isfinite(grid).all()
        and ((0 <= grid) & (grid <= 1)).all(),
        "Bad grid",
    )
    items = []
    skipped = agree = 0
    for i, j in keys:
        a, b = rows[i][endpoint], rows[j][endpoint]
        if a is None or b is None:
            skipped += 1
            continue
        if a == b:
            agree += 1
            continue
        # Orient towards the factual positive for scoring only.
        if not a:
            i, j = j, i
        diff = swap(grid, i, j)
        items.append(dict(win=rows[i]["slot"], miss=rows[j]["slot"], **diff))
    n = len(items)
    check(len(keys) == agree + skipped + n, "Lost comparison")
    result = dict(pairs=len(keys), unknown_or_ineligible=skipped, concordant=agree, discordant=n)
    for k in ("factual", "common_station", "common_hand"):
        v = [x[k] for x in items]
        result[k] = dict(
            credit=sum(map(credit, v)),
            ties=v.count(0.0),
            correct=sum(t > 0 for t in v),
            mean_margin=math.fsum(v) / n if n else None,
        )
    result["both_station_directions"] = sum(min(x["station_i"], x["station_j"]) > 0 for x in items)
    if detail:
        result["items"] = items
    return result


def aggregate(parts):
    fields = (
        "pairs",
        "unknown_or_ineligible",
        "concordant",
        "discordant",
        "both_station_directions",
    )
    out = {k: sum(v[k] for v in parts) for k in fields}
    for k in ("factual", "common_station", "common_hand"):
        out[k] = {t: sum(v[k][t] for v in parts) for t in ("credit", "ties", "correct")}
    return out


def quality(scores, rows, endpoint="joint"):
    check(
        len(scores) == len(rows)
        and np.isfinite(scores).all()
        and ((0 < scores) & (scores < 1)).all(),
        "Invalid forecast",
    )
    idx = [i for i, r in enumerate(rows) if r[endpoint] is not None]
    if not idx:
        return dict(n=0, positive=0, brier=None, logloss=None)
    y = np.array([int(rows[i][endpoint]) for i in idx])
    p = scores[idx]
    return dict(
        n=len(idx),
        positive=int(y.sum()),
        brier=float(np.mean((p - y) ** 2)),
        logloss=float(-np.mean(np.where(y == 1, np.log(p), np.log1p(-p)))),
        mean=float(p.mean()),
    )


def observed(rows, grid, endpoint="joint", detail=False):
    parents = sorted(set(r["parent"] for r in rows))
    losses = []
    for tag in parents:
        idx = [i for i, r in enumerate(rows) if r["parent"] == tag]
        losses.append(quality(grid.diagonal()[idx], [rows[i] for i in idx], endpoint))
    return dict(
        **quality(grid.diagonal(), rows, endpoint),
        by_parent=losses,
        repeats=matched(rows, grid, group(rows, "repeats"), endpoint, detail),
        across=matched(rows, grid, group(rows, "across"), endpoint),
        racks=matched(rows, grid, group(rows, "racks"), endpoint)
    )


def sensitivity(rows, grid):
    side = []
    for layout in ("IO", "OI"):
        idx = [i for i, r in enumerate(rows) if r["layout"] == layout]
        g = grid[np.ix_(idx, idx)]
        avg = g.mean()
        hand = g.mean(1, keepdims=True) - avg
        station = g.mean(0, keepdims=True) - avg
        side.append(
            np.array([float((x * x).mean()) for x in (hand, station, g - avg - hand - station)])
        )
    raw = sum(side) / len(side)
    return dict(
        energy=raw.tolist(), share=(raw / raw.sum()).tolist() if raw.sum() > 1e-15 else None
    )


def choices(rows, menus, command):
    actions = menus.argmax(-1)
    actual = np.array([GOALS.index(r["goal"]) for r in rows])
    check(
        menus.shape == (len(rows), 7) and np.isfinite(menus).all() and (menus > 0).all(),
        "Bad actions",
    )
    best = np.sort(menus, axis=-1)
    per_layout = {}
    for tag in ("IO", "OI"):
        xs = [int(a) for a, r in zip(actions, rows) if r["layout"] == tag]
        per_layout[tag] = [xs.count(k) for k in range(7)]
    return dict(
        counts=per_layout,
        assigned_match=int((actions == actual).sum()),
        versus_command=int((actions != command.argmax(-1)).sum()),
        median_margin=float(np.median(best[:, -1] - best[:, -2])),
        within_rack_variation=sum(sum(v) - max(v) for v in per_layout.values()),
        choices=actions.tolist(),
    )
