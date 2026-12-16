"""Descriptive checks added after I-09 scoring. No training, decisions or data exclusions."""

from collections import Counter
import json
from statistics import mean, median, pstdev
from handoff.check_v226_redesign import PANEL, NAMES, DIETS, at, read, signed, check


def zoom():
    result = signed(at("results"))["results"]
    check(
        result["primary"]["total"]["n"] == 112 and result["paired"]["total"]["n"] == 56,
        "Incomplete comparison",
    )
    prep = signed(at("practice-hands"))["records"]
    test = signed(at("test-hands"))["records"]
    sets = signed(at("optimizer-inputs"))["cohorts"]
    shadow = signed(at("shadow"))["comparisons"]
    rows = read(at("assignments"))["rows"][84:]
    heights = [1000 * t["xyz"][2] for t in test]
    raised = [i for i, r in enumerate(rows) if r["mode"] == "flat2"]
    cues = {}
    for d in DIETS:
        z = [1000 * prep[i]["xyz"][2] for i in sets[d]["indices"]]
        mu, sd = mean(z), pstdev(z)
        cues[d] = dict(
            low_mm=min(z),
            high_mm=max(z),
            mean_mm=mu,
            sd_mm=sd,
            above_fit_range=sum(heights[i] > max(z) for i in raised),
            median_distance_sd=median(abs(heights[i] - mu) / sd for i in raised),
        )
    changes = [heights[r["flat2"]] - heights[r["free"]] for r in result["pairs"]]
    effects = {}
    for outcome in ("primary", "paired"):
        for h in (13, 17):
            t = [v for k, v in result[outcome]["goal"].items() if json.loads(k)[1] == h]
            check(len({u["n"] for u in t}) == 1, "Different command weights")
            effects[f"{outcome}_{h}"] = dict(
                n=sum(u["n"] for u in t),
                mse={n: mean(u["arms"]["balanced"][n] for u in t) for n in NAMES},
            )
    margins = {}
    for rack in ("IO", "OI"):
        subset = [t for t in shadow if rows[t["index"]]["layout"] == rack]
        margins[rack] = {}
        for j, name in enumerate(NAMES):
            gaps = []
            radii = []
            exchanged = []
            for t in subset:
                u = t["own"][1][j]
                own = [a[j] for a in t["scores"][1]]
                other = [a[j] for a in t["replaced"][1]]
                gaps.append(own[u] - max(own[:u] + own[u + 1 :]))
                radii.append(max(abs(a - b) for a, b in zip(own, other, strict=True)))
                exchanged.append(other[u] - max(other[:u] + other[u + 1 :]))
            margins[rack][name] = dict(
                choices=dict(Counter(str(PANEL[t["own"][1][j]]) for t in subset)),
                min_margin=min(gaps),
                median_margin=median(gaps),
                max_perturbation=max(radii),
                guaranteed_same=sum(a > 2 * b for a, b in zip(gaps, radii, strict=True)),
                min_exchanged_margin=min(exchanged),
            )
    return dict(
        status="Post-scoring descriptive arithmetic only. Never used for model or choice selection.",
        estimated_height_training=cues,
        raised_range_mm=[min(heights[i] for i in raised), max(heights[i] for i in raised)],
        median_sensed_change_mm=median(changes),
        by_command_height=effects,
        balanced_held_rack=margins,
    )


def display():
    from handoff.check_v226_redesign import serial

    return serial(zoom()).decode()


if __name__ == "__main__":
    print(display(), end="")
