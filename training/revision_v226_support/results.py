"""Within-command support contrast. The unit of replication is a reset parent."""

from itertools import combinations, product
from collections import Counter
import math
import numpy as np
from training.revision_v22.contracts import check, load, digest, serial
from training.revision_v226_camera.readout import sign, signed
from . import measure, before, registration as reg, predict
import time

FILE = reg.REPORT / "results.json"
THRESHOLDS = {"z": 1.0, "x": 1.0, "y": 1.0, "pitch": 1.0, "gap": 0.25}
FAMILIES = ("free", "flat2")
RACKS = ("IO", "OI")


def match(rows, cfg):
    check(len(rows) == 4, "Two attempts in each family required")
    xy, angle, joint = [], [], []
    for a, b in combinations(rows, 2):
        xy.append(float(np.linalg.norm(np.subtract(a["xyz"][:2], b["xyz"][:2])) * 1000))
        v, w = np.asarray(a["axis"]), np.asarray(b["axis"])
        check(
            np.isclose(np.linalg.norm(v), 1.0) and np.isclose(np.linalg.norm(w), 1.0),
            "Invalid orientation",
        )
        angle.append(float(np.degrees(np.arccos(np.clip(abs(v @ w), 0, 1)))))
        joint.append(float(abs(np.subtract(a["initial_joints"], b["initial_joints"])).max()))
    ok = (
        max(xy) <= cfg["max_sensed_xy_delta_mm"]
        and max(angle) <= cfg["max_sensed_axis_delta_deg"]
        and max(joint) <= cfg["max_joint_delta"]
    )
    return dict(eligible=ok, xy_mm=max(xy), angle_deg=max(angle), joints=max(joint), pairs=len(xy))


def separation(v, r, minimum):
    """Rows are free 0, free 1, flat2 0, flat2 1. Expand both uncertainty intervals."""
    v = np.asarray(v, float)
    r = np.asarray(r, float)
    check(
        v.shape == r.shape == (4,)
        and np.isfinite(v).all()
        and np.isfinite(r).all()
        and (r >= 0).all()
        and minimum > 0,
        "Incomplete grouped measurement",
    )
    lower = float((v - r)[2:].min() - (v + r)[:2].max())
    upper = float((v + r)[2:].max() - (v - r)[:2].min())
    return dict(
        lower=lower, upper=upper, sign=1 if lower >= minimum else -1 if upper <= -minimum else 0
    )


def comparison(rows, field):
    values = []
    radii = []
    for row in rows:
        h = row["hand"]
        if h is None or (field != "gap" and h["optical"] is None):
            return None
        if field in ("pitch", "gap"):
            values.append(h[field])
        else:
            axis = "xyz".index(field)
            values.append(h["optical"]["centre_mm"][axis])
            radii.append(h["optical"]["sensitivity_mm"][axis])
    f0, f1, t0, t1 = values
    return dict(
        values=values,
        difference=(t0 + t1 - f0 - f1) * 0.5,
        within=[abs(f0 - f1), abs(t0 - t1)],
        nominal=separation(values, [0.0] * 4, THRESHOLDS[field]),
        sensitivity=separation(values, radii, THRESHOLDS[field]) if radii else None,
    )


def crossed(rows, observed, cfg):
    check(
        len(rows) == len(observed) == 112
        and [r["slot"] for r in rows] == [o["slot"] for o in observed],
        "Wrong denominator",
    )
    records = []
    keys = {
        (r["ordinal"], r["layout"], tuple(r["goal"]), r["mode"], r["repeat"]): i
        for i, r in enumerate(rows)
    }
    check(len(keys) == 112 and len(set(r["slot"] for r in rows)) == 112, "Duplicate assignment")
    for parent, layout, goal in product(range(2), RACKS, cfg["panel_mm"]):
        indices = [
            keys[parent, layout, tuple(goal), f, rep] for f, rep in product(FAMILIES, range(2))
        ]
        block = [observed[i] for i in indices]
        matched = (
            dict(eligible=False, pairs=0, reason="interruption")
            if any(o.get("interruption") for o in block)
            else match(block, cfg["matching"])
        )
        records.append(
            dict(
                parent=parent,
                layout=layout,
                goal=goal,
                indices=indices,
                match=matched,
                accepted=all(v["accepted"] for v in block),
                fields={name: comparison(block, name) for name in THRESHOLDS},
            )
        )
    return records


def median(values):
    return float(np.median(values)) if values else None


def witness(records, field, mode):
    nodes = [x for x in records if x["fields"][field] is not None]
    linked = [x for x in nodes if x["accepted"] and x["match"]["eligible"]]
    index = {
        (x["layout"], tuple(x["goal"]), x["parent"]): x["fields"][field][mode]["sign"]
        for x in linked
    }
    both = []
    for layout, goal, p in index:
        if p == 1 or (layout, goal, 1) not in index:
            continue
        a, b = index[layout, goal, 0], index[layout, goal, 1]
        both.append(
            dict(layout=layout, goal=list(goal), directions=[a, b], separated=(a == b and a != 0))
        )
    confirmed = [v for v in both if v["separated"]]
    return dict(
        readable_blocks=len(nodes),
        eligible_blocks=len(linked),
        separated_blocks=sum(v != 0 for v in index.values()),
        complete_contrasts=len(both),
        unexplained_or_missing=14 - len(both),
        contrasts=both,
        confirmed=confirmed,
        median_signed=median([x["fields"][field]["difference"] for x in linked]),
        median_abs=median([abs(x["fields"][field]["difference"]) for x in linked]),
        median_within=median([a for x in linked for a in x["fields"][field]["within"]]),
    )


def error(p, y):
    check(
        p.shape == (4, 4, 4)
        and y.shape == (4, 4)
        and np.isfinite(p).all()
        and np.isfinite(y).all(),
        "Incomplete grip",
    )
    return ((p - y[:, None, :]) ** 2).mean(-1)


def code_loss(losses):
    if not losses:
        return dict(n=0, scores=None)
    arr = np.stack(losses)
    avg = arr.mean((0, 1))
    check(arr.shape == (len(losses), 4, 4), "Fold reduction")
    return dict(
        n=len(losses),
        scores=dict(zip(predict.NAMES, avg.tolist())),
        per_fold=arr.mean(0).tolist(),
        combined_minus_command=float(avg[1] - avg[0]),
        lower_combined=int((arr[:, :, 1].mean(1) < arr[:, :, 0].mean(1)).sum()),
    )


def grouped(losses, rows):
    return dict(
        total=code_loss(list(losses.values())),
        **{
            name: {
                str(k): code_loss([v for i, v in losses.items() if rows[i][name] == k])
                for k in sorted({r[name] for r in rows})
            }
            for name in ("mode", "ordinal", "layout", "repeat")
        }
    )


def forecasts(rows, observed, predictions, blocks):
    all_items = {}
    predicted = {}
    actual = {}
    for i, (r, o, z) in enumerate(zip(rows, observed, predictions, strict=True)):
        if z is None or o["hand"] is None:
            continue
        j = o["index"]
        check(
            r["goal"] == before.old.GOALS[j] and z.shape == predict.SHAPE, "Wrong executed branch"
        )
        # Keep all four coordinate systems separate. Average seed predictions, never labels.
        predicted[i] = z[:, :, :, j, :].mean(1)
        actual[i] = np.asarray(o["hand"]["codes"], float)
        all_items[i] = error(predicted[i], actual[i])
    principal = {
        i: v for i, v in all_items.items() if observed[i]["accepted"] and observed[i]["exact"]
    }
    clear = {i: v for i, v in principal.items() if observed[i]["hand"]["optical"] is not None}
    effects = []
    for b in blocks:
        indices = b["indices"]
        if not b["match"]["eligible"] or not all(i in principal for i in indices):
            continue

        def shift(data):
            a, b, c, d = (data[i] for i in indices)
            return 0.5 * ((c - a) + (d - b))

        dp, dy = shift(predicted), shift(actual)
        check(not np.any(dp[:, 0, :]), "Command prior sees preparation")
        mse = error(dp, dy)
        effects.append(
            dict(
                indices=indices,
                layout=b["layout"],
                parent=b["parent"],
                goal=b["goal"],
                mse=mse.tolist(),
                target_rms=float(np.sqrt((dy**2).mean())),
                predicted_rms=float(np.sqrt((dp[:, 1, :] ** 2).mean())),
            )
        )
    return dict(
        primary=grouped(principal, rows),
        resolved=grouped(clear, rows),
        all_readable=grouped(all_items, rows),
        difference=code_loss([np.array(x["mse"]) for x in effects]),
        shifts=effects,
        by_record={str(k): v.tolist() for k, v in all_items.items()},
    )


def census(data):
    with_hand = [v["hand"] for v in data if v["hand"] is not None]
    return dict(
        n=len(data),
        lifted=sum(v["lifted"] for v in data),
        achieved=len(with_hand),
        accepted=sum(v["accepted"] for v in data),
        exact=sum(v["exact"] for v in data),
        resolved=sum(h["optical"] is not None for h in with_hand),
        accepted_unresolved=sum(h["gate"] is True and h["optical"] is None for h in with_hand),
        blackout_accepted=sum(h["blackout"] is True for h in with_hand),
        unknown_gate=sum(h["gate"] is None for h in with_hand),
        failures=dict(Counter(h["reason"] for h in with_hand if h["reason"])),
        statuses=dict(Counter(v["status"] for v in data)),
    )


def audit():
    rows, _, pred = measure.open_panel()
    observed = measure.read(rows)
    blocks = crossed(rows, observed, reg.config())
    effects = {
        f: {
            m: witness(blocks, f, m)
            for m in (("nominal",) if f in ("pitch", "gap") else ("nominal", "sensitivity"))
        }
        for f in THRESHOLDS
    }
    counts = {f: census([v for r, v in zip(rows, observed) if r["mode"] == f]) for f in FAMILIES}
    return dict(
        observations=digest(measure.OBS),
        assignment=digest(reg.SIGN),
        forecasts=digest(before.FILE),
        thresholds=THRESHOLDS,
        census=census(observed),
        by_preparation=counts,
        parents=2,
        matched_blocks=sum(b["match"]["eligible"] for b in blocks),
        effects=effects,
        blocks=blocks,
        predictions=forecasts(rows, observed, pred, blocks),
        verdict="INCOMPLETE",
        promotion=False,
        placements=0,
        autonomous_credit=False,
    )


def run(again=False):
    data = audit()
    if not again:
        sign(FILE, dict(stamp=time.time_ns(), results=data))
    report = signed(FILE)
    check(
        report["stamp"] > signed(measure.OBS)["stamp"]
        and serial(report["results"]) == serial(data),
        "Effect drift",
    )
    print(data["census"])
    print("Primary effect", data["effects"]["z"]["nominal"])
    print("Forecast", data["predictions"]["primary"]["total"])


if __name__ == "__main__":
    run()
