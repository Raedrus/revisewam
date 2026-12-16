"""Exploratory readback after I-08. No registration change or fitting."""

from dataclasses import replace
from collections import Counter
from statistics import median
import time
import numpy as np
from training.revision_v22.contracts import check, load, digest, serial, hashes, ROOT, PANEL
from training.revision_v226.boundary import localize
from training.revision_v226_camera.readout import signed, sign
from training.revision_v226_transfer import protocol as old
from . import before, registration as reg, results, measure, sources, visibility

FILE = reg.REPORT / "input-audit.json"


def audit():
    rows, forecasts, _ = measure.open_panel()
    measured = measure.read(rows)
    result = signed(results.FILE)["results"]
    prior = old.registered()["A_fit"]
    slots = {r["slot"] for r in prior}
    population = [
        r for r in load(old.PRACTICE)["rows"] if r["role"] == "A_fit" and r["slot"] in slots
    ]
    check(len(population) == len(slots) == 28, "Wrong previous population")
    z = []
    identical = 0
    mask_delta = []
    for row, pre, observed in zip(rows, forecasts["records"], measured, strict=True):
        check(pre["slot"] == observed["slot"] == row["slot"], "Different inputs")
        if not pre["known"]:
            z.append(None)
            continue
        first = sources.initial(reg.STORE / row["slot"])
        check(first.key() == pre["observation"], "Incorrect starting exposure")
        pickup = localize(first)
        z.append(1000 * float(pickup.center[2]))
        if "xyz" in observed:
            mask_delta.append(abs(z[-1] - 1000 * float(observed["xyz"][2])))
        # A software dependency test only. No altered image, actor call, command or alternate trajectory.
        changed = replace(pickup, center=(*pickup.center[:2], pickup.center[2] + 0.001))
        for g, action in zip(pre["goals"], PANEL, strict=True):
            check(pickup.goal(action).hex() == g, "Original wire drift")
            identical += int(changed.goal(action) == pickup.goal(action))
    groups = []
    for b in result["blocks"]:
        if not (
            b["accepted"] and b["match"]["eligible"] and all(z[k] is not None for k in b["indices"])
        ):
            continue
        f, g, s, t = (z[k] for k in b["indices"])
        groups.append(
            dict(
                parent=b["parent"],
                rack=b["layout"],
                goal=b["goal"],
                indices=b["indices"],
                change_mm=(s + t - f - g) / 2,
                repeats_mm=[s - f, t - g],
                within_mm=[abs(g - f), abs(t - s)],
            )
        )
    values = [x["change_mm"] for x in groups]
    errors = result["predictions"]["by_record"]
    by_goal = []
    for j, action in enumerate(old.GOALS):
        ids = [
            i for i, r in enumerate(measured) if r["index"] == j and r["accepted"] and r["exact"]
        ]
        by_goal.append(
            dict(
                action=action,
                n=len(ids),
                readable=sum(measured[i]["hand"]["optical"] is not None for i in ids),
                errors=dict(
                    zip(
                        before.predict.NAMES,
                        np.mean([errors[str(i)] for i in ids], axis=(0, 1)).tolist(),
                    )
                ),
            )
        )
    return dict(
        timing="post hoc sensor dependency audit only",
        pre=digest(before.FILE),
        prior=digest(old.PRACTICE),
        analysis=digest(results.FILE),
        visibility=digest(visibility.FILE),
        height_mm=z,
        sources=hashes(
            [
                reg.DIR / "input_audit.py",
                ROOT / "training/revision_v2/control_data.py",
                ROOT / "training/revision_v2/sensors.py",
                ROOT / "training/revision_v226/boundary.py",
                ROOT / "training/revision_v226/prediction.py",
                old.DIR / "forecast.py",
            ]
        ),
        groups=groups,
        by_goal=by_goal,
        same_goal_bytes=identical,
        checked_goals=sum(x is not None for x in z) * 7,
        training_conditions=dict(Counter(x["mode"] for x in population)),
        max_difference_vs_full_camera_mm=max(mask_delta),
        n=len(values),
        minimum_mm=min(values),
        median_mm=median(values),
        maximum_mm=max(values),
        both_positive=sum(min(r["repeats_mm"]) > 0 for r in groups),
        within_mm=median([v for r in groups for v in r["within_mm"]]),
    )


def run(again=False):
    data = audit()
    if not again:
        sign(FILE, dict(stamp=time.time_ns(), report=data))
    check(serial(signed(FILE)["report"]) == serial(data), "Different masked pose evidence")
    print({k: v for k, v in data.items() if k not in ("groups", "by_goal", "height_mm", "sources")})


if __name__ == "__main__":
    run()
