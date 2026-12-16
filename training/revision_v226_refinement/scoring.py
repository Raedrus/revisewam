"""Post-lock scoring. Keep coincident executions, nominal reset proxies and unknowns separate."""

from collections import Counter
import numpy as np

from training.revision_v22.contracts import check, digest, load, serial, publish
from training.revision_v226_camera.readout import signed
from training.revision_v226_transfer import events, pairs, protocol as old
from . import study, menus
from .conditional import ARMS

RESULT = study.REPORT / "metrics.json"


def actions(rows):
    return np.array([old.GOALS.index(r["goal"]) for r in rows])


def read():
    result, prior = menus.verify()
    records = events.run(True)
    rows = records["route"]
    check(
        len(rows) == 42
        and all(r["role"] == "route_fit" and r["joint"] is not None for r in rows)
        and [r["slot"] for r in rows] == signed(menus.LOCK)["slots"],
        "Changed scoring cohort",
    )
    return rows, result, prior


def branch_lookup(rows):
    lookup = {}
    for i, r in enumerate(rows):
        key = r["parent"], r["layout"]
        cell = lookup.setdefault(key, {})
        j = old.GOALS.index(r["goal"])
        check(j not in cell, "Duplicate nominal branch")
        cell[j] = i
    check(
        len(lookup) == 6 and all(set(x) == set(range(7)) for x in lookup.values()),
        "Incomplete nominal menus",
    )
    return np.array([[lookup[r["parent"], r["layout"]][j] for j in range(7)] for r in rows])


def paired(rows, selected, baseline):
    """Nonparametric bounds on the same-image gain under binary outcomes.

    An identical intent has zero decision gain by construction. For a changed
    choice, unknown outcomes range over the full interval [0,1].
    """
    index = branch_lookup(rows)
    which = actions(rows)
    y = np.asarray([int(r["joint"]) for r in rows])
    case = np.arange(len(rows))
    old_idx = index[case, baseline]
    new_idx = index[case, selected]
    diff = y[new_idx] - y[old_idx]
    changed = selected != baseline
    common = (selected == which) & changed
    reference = (baseline == which) & changed
    low = np.where(changed, np.where(common, y, 0) - np.where(reference, y, 1), 0)
    high = np.where(changed, np.where(common, y, 1) - np.where(reference, y, 0), 0)
    return dict(
        changed=int(changed.sum()),
        same_intent=int((~changed).sum()),
        changed_new_executed=int(common.sum()),
        changed_old_executed=int(reference.sum()),
        neither_executed=int((changed & ~(common | reference)).sum()),
        identified_gain_interval=[int(low.sum()), int(high.sum())],
        proxy_wins=int((diff > 0).sum()),
        proxy_losses=int((diff < 0).sum()),
        proxy_ties=int((diff == 0).sum()),
        proxy_changed_wins=int((changed & (y[new_idx] == 1) & (y[old_idx] == 1)).sum()),
        changed_rows=[
            dict(
                row=int(i),
                previous=int(baseline[i]),
                current=int(selected[i]),
                actually_executed=int(which[i]),
                previous_match=int(old_idx[i]),
                current_match=int(new_idx[i]),
                proxy_difference=int(diff[i]),
            )
            for i in np.flatnonzero(changed)
        ],
    )


def losses(rows, scores):
    check(scores.shape == (42,), "Missing factual forecast")
    groups = {}
    for field in ("parent", "layout"):
        groups[field] = {}
        for value in sorted({r[field] for r in rows}):
            ix = [i for i, r in enumerate(rows) if r[field] == value]
            groups[field][value] = pairs.quality(scores[ix], [rows[i] for i in ix])
    return dict(pairs.quality(scores, rows), groups=groups)


def study_arm(rows, full, survival, compare):
    check(full.shape == (42, 7) and np.isfinite(full).all() and (full > 0).all(), "Bad score menu")
    y = np.array([r["joint"] for r in rows])
    selected = full.argmax(-1)
    logged = actions(rows)
    match = logged == selected
    raw = full[np.arange(len(rows)), logged]
    nominal = branch_lookup(rows)[np.arange(len(rows)), selected]
    return dict(
        conditional=losses(rows, raw / survival),
        marginal=pairs.quality(raw, rows),
        choices=selected.tolist(),
        assigned_match=int(match.sum()),
        assigned_match_clear=int(y[match].sum()),
        proxy_clear=int(y[nominal].sum()),
        proxy_unique_sources=len(set(nominal)),
        versus={label: paired(rows, selected, s.argmax(-1)) for label, s in compare.items()},
    )


def crossing(folds, ids):
    # Reuse each observed station with every factual reset prediction. No repeated outcomes.
    grid = []
    for p, r, q, _, _, _ in folds:
        law = r[:, :, np.arange(42), ids]
        coarse = p[:, :, np.arange(42), ids]
        check(law.shape == (3, 7, 42, 4, 2) and coarse.shape == (2, 3, 42, 4), "Changed indexing")
        by_image = []
        for j in range(42):
            response = menus.stable.expected(law[None], q[:, :, None, j, None, :, :])
            value = menus.stable.expected(coarse[None, :, :, None], response[:, None])
            by_image.append(value)
        grid.append(np.stack(by_image, -1))
    return np.stack(grid)


def audit():
    rows, records, old_pre = read()
    indices = actions(rows)
    previous = records["menu"]
    folds = [menus.fold(k, f, old_pre) for k, f in enumerate(records["responses"])]
    survival = previous["survival"]
    scores = np.array(previous["scores"])
    base = np.array(previous["baseline"])
    point = np.array(previous["point"])
    grid = crossing(folds, indices)
    # [fold,head,coarse,seed,variant,factual,station]
    average = grid.mean((0, 3))
    observed = np.diagonal(average, axis1=-2, axis2=-1)
    check(
        np.allclose(
            observed * survival,
            np.take_along_axis(scores, indices[None, None, None, :, None], axis=-1)[..., 0],
            rtol=0,
            atol=1e-14,
        ),
        "Station crossing did not preserve factual scores",
    )
    result = {}
    for h, name in enumerate(menus.HEADS):
        refs = {
            "old_combined": base[h, 0],
            "old_command": base[h, 1],
            "continuous_combined": point[h, 0],
            "continuous_command": point[h, 1],
        }
        data = {
            k: study_arm(rows, v, survival, {"continuous_command": point[h, 1]})
            for k, v in refs.items()
        }
        output = {}
        for c, source in enumerate(menus.MASS):
            comparison = {
                **refs,
                **{
                    label: scores[h, c, ARMS.index(label)]
                    for label in ("uniform", "command", "prior", "restricted", "shuffled")
                },
            }
            output[source] = {}
            for j, arm in enumerate(ARMS):
                a = study_arm(rows, scores[h, c, j], survival, comparison)
                z = average[h, c, j]
                a["repeats"] = pairs.matched(rows, z, pairs.group(rows, "repeats"), detail=True)
                a["across"] = pairs.matched(rows, z, pairs.group(rows, "across"))
                a["models"] = [
                    [pairs.quality(grid[k, h, c, s, j].diagonal(), rows) for s in range(3)]
                    for k in range(4)
                ]
                output[source][arm] = a
        result[name] = dict(baselines=data, forecasts=output)
    return dict(
        sealed=digest(menus.RESULT),
        events=digest(events.TRUTH),
        heads=result,
        counts=dict(
            assigned=len(rows),
            parents=len(set(r["parent"] for r in rows)),
            opened=sum(int(r["opening"]) for r in rows),
            cleared=sum(int(r["joint"]) for r in rows),
            menus=len(set((r["parent"], r["layout"]) for r in rows)),
        ),
        disposition="KEEP",
        promotion=False,
        seat_authority=False,
    )


if __name__ == "__main__":
    data = audit()
    publish(RESULT, data)
    v = data["heads"]["bilinear"]["forecasts"]["combined"]
    for k, t in v.items():
        print(
            k, t["conditional"]["brier"], t["repeats"]["common_station"]["credit"], t["proxy_clear"]
        )
    print(v["scene"]["versus"]["old_combined"])
