"""Locked sensor-only outcomes and grip errors, preceding the independent audit."""

from collections import Counter
from itertools import combinations
import numpy as np
from training.revision_v22.contracts import check, digest
from training.revision_v226_camera.readout import signed
from training.revision_v226_redesign import metrics
from . import registration as reg, forecast, observe, motors, contrast, protocol as host

FILE = reg.REPORT / "sensor-results.json"


def accuracy(rows, obs, decisions, grips, rankings, alignment):
    keep = {(p["parent"], p["rack"]): p["eligible"] for p in alignment}
    predictions = {}
    measured = {}
    index = {}
    picked = []
    for i, (r, t, f, s) in enumerate(zip(rows, obs, decisions, rankings, strict=True)):
        check(
            r["slot"] == t["slot"] == f["slot"] == s["slot"] and f["usable"] == s["usable"],
            "Ranking without forecast",
        )
        key = contrast.cellkey(r)
        index[key] = i
        if f["usable"]:
            scores = np.asarray(s["scores"], float)
            check(
                scores.shape == (2, 7, 18) and np.array_equal(scores.argmax(1), s["choices"]),
                "Wrong argmax",
            )
            picked.append(i)
        if not t["available"]:
            continue
        j = t["index"]
        check(
            t["accepted"] and t["exact"] and f["goals"][j] == t["goal"],
            "Different factual argument",
        )
        predictions[i] = grips[f["position"], :, j]
        measured[i] = np.asarray(t["hand"]["codes"], float)
    ids = list(predictions)
    primary = metrics.summarize(
        [predictions[i] for i in ids], [measured[i] for i in ids], [rows[i] for i in ids]
    )
    check(len(index) == 168, "Wrong action inventory")
    changes = {}
    for first, second in contrast.PAIRS:
        comparisons = []
        pairs = []
        for i, r in enumerate(rows):
            if r["mode"] != first:
                continue
            k = index[r["ordinal"], r["layout"], second, tuple(r["goal"]), r["repeat"]]
            if i in picked and k in picked:
                comparisons.append([i, k])
            if keep[r["ordinal"], r["layout"]] and i in predictions and k in predictions:
                pairs.append([i, k])
        change = metrics.summarize(
            [predictions[k] - predictions[i] for i, k in pairs],
            [measured[k] - measured[i] for i, k in pairs],
            [{a: rows[i][a] for a in ("ordinal", "layout", "goal")} for i, k in pairs],
        )
        changes[first + "_" + second] = dict(
            matched_ids=pairs, pairs_with_ranking=comparisons, change=change
        )
    choices = {}
    for z, name in enumerate(forecast.NAMES):

        def choice(i, j=z):
            return rankings[i]["choices"][1][j]

        choices[name] = dict(
            n=len(picked),
            vs_C=sum(choice(i) != choice(i, 0) for i in picked),
            vs_mean=sum(choice(i) != choice(i, 13) for i in picked),
            changes={
                k: sum(choice(i) != choice(j) for i, j in data["pairs_with_ranking"])
                for k, data in changes.items()
            },
            counts={
                l: [
                    sum(rows[i]["layout"] == l and choice(i) == j for i in picked) for j in range(7)
                ]
                for l in contrast.TRACKS
            },
        )
    return dict(
        factual_ids=ids,
        primary=primary,
        changes=changes,
        names=list(forecast.NAMES),
        choices=choices,
        control="I-09 frozen balanced forecasts. Initial images only. No live decision or update.",
    )


def run(rows, b, replay=False):
    measured = signed(observe.FILE)
    verification = signed(motors.FILE)
    rank = signed(forecast.RANK)
    choices, values = forecast.frozen(rows)
    check(
        measured["rank"] == digest(forecast.RANK)
        and verification["observations"] == digest(observe.FILE)
        and choices["stamp"] < rank["stamp"] < measured["stamp"] < verification["stamp"],
        "Early grip outcomes",
    )
    evidence = measured["records"]
    sensor = contrast.report(rows, evidence, reg.config())
    diagnostic = accuracy(
        rows, evidence, choices["records"], values, rank["records"], sensor["alignment"]
    )
    body = dict(
        scope=digest(host.SCOPE),
        motions=digest(motors.FILE),
        observations=digest(observe.FILE),
        forecasts=digest(forecast.FORECAST),
        release=sensor,
        diagnostic=diagnostic,
        disposition="KEEP",
        authorized=False,
    )
    host.write(FILE, body, verification["stamp"], replay)
    print(
        "Signed sensor outcomes",
        sensor["total"],
        "paired grip changes",
        len(diagnostic["changes"]["open_g16"]["matched_ids"]),
        flush=True,
    )
