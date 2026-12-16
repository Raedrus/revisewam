"""Complete frozen comparison. All command and layout tags are joined here after both locks."""

import numpy as np

from training.revision_v22.contracts import check, load, digest, publish, serial
from training.revision_v226_camera.readout import signed
from training.revision_v226_release.model import ARMS
from .protocol import REPORT, GOALS, OLD
from . import after, before, controls, events, bridge
from .pairs import observed, group, aggregate, matched, quality, choices, sensitivity
from .forecast import NAMES

FILE = REPORT / "measurements.json"


def posterior(rows, held, folded):
    check(len(rows) == 42 and len(held) == 56, "Wrong record count")
    q = np.stack([x[1] for x in folded])
    opening = q[..., 0].mean(2)
    joint = q.prod(-1).mean(2)
    src = signed(OLD / "source.json")
    result = {}
    for a, key in enumerate(ARMS):
        summary = {}
        for endpoint in ("joint", "opening", "withdrawal"):
            numerator = opening if endpoint == "opening" else joint
            scales = opening if endpoint == "withdrawal" else np.ones_like(numerator)
            value = numerator[:, a, 14:, 14:].mean(0) / scales[:, a, 14:, 14:].mean(0)
            base = observed(rows, value, endpoint, True)
            pairs = []
            transfer = []
            for k, z in enumerate(src["folds"]):
                actual = [held[i] for i in z["held"]] + rows
                at = numerator[k, a] / scales[k, a]
                pairs.append(matched(actual, at, group(actual, "repeats", 14), endpoint, True))
                transfer.append(observed(rows, at[14:, 14:], endpoint))
            base.update(
                secondary=aggregate(pairs),
                secondary_by_fold=pairs,
                by_model=transfer,
                dependence=sensitivity(rows, value),
                diagonal=value.diagonal().tolist(),
            )
            check(
                base["repeats"]["pairs"] == 42 and base["secondary"]["pairs"] == 168,
                "Wrong pairing",
            )
            summary[endpoint] = base
        result[key] = summary
    return result


def early(rows, pre, grid):
    modes = pre["menu"]
    chosen = [GOALS.index(r["goal"]) for r in rows]
    ii = np.arange(42)
    menus = np.array(modes["scores"])
    aggregate = np.mean(grid, axis=0)
    out = {}
    for l, law in enumerate(modes["laws"]):
        out[law] = {}
        for a, head in enumerate(ARMS):
            out[law][head] = {}
            for m, mode in enumerate(NAMES):
                orig = menus[l, a, m]
                cross = aggregate[l, a, m, ii, chosen, :]
                check(
                    np.allclose(
                        orig[ii, chosen], modes["survival"] * cross.diagonal(), atol=1e-14, rtol=0
                    ),
                    "Observed branch mismatch",
                )
                check(list(orig.argmax(-1)) == modes["actions"][l][a][m], "Unregistered choice")
                choice = choices(rows, orig, menus[l, a, 0])
                predictions = observed(rows, cross, detail=True)
                predictions.update(
                    choice=choice,
                    marginal=quality(orig[ii, chosen], rows),
                    diagonal=cross.diagonal().tolist(),
                    versus_vision=int(
                        np.count_nonzero(orig.argmax(-1) != menus[l, a, 1].argmax(-1))
                    ),
                )
                predictions["by_model"] = [
                    dict(
                        quality(g.diagonal(), rows),
                        repeats=matched(rows, g, group(rows, "repeats")),
                    )
                    for g in grid[:, l, a, m][:, ii, chosen, :]
                ]
                out[law][head][mode] = predictions
    return out


def grip(rows, folded):
    actual = np.array([GOALS.index(r["goal"]) for r in rows])
    result = []
    for k, (codes, _, _) in enumerate(folded):
        law, z = bridge.predictions(k)
        t = law["basis"]
        scale = np.asarray(t["scale"])
        centres = np.asarray(t["centres"])
        measured = codes[14:]
        cell = (np.square((measured[:, None] - centres[None]) / scale).sum(-1)).argmin(-1)
        modes = {}
        for m, name in enumerate(NAMES):
            observed = z[:, m][:, np.arange(42), actual]
            a = observed.mean(0)
            p = a[:, :4]
            p = p / p.sum(1, keepdims=True)
            y = np.eye(4)[cell]
            modes[name] = dict(
                accuracy=int((p.argmax(1) == cell).sum()),
                brier=float(np.mean(0.5 * np.square(p - y).sum(-1))),
                point_standardized_mse=float(np.mean(np.square((a[:, 4:] - measured) / scale))),
                mixture_standardized_mse=float(
                    np.mean(np.square((p @ centres - measured) / scale))
                ),
                by_seed=[int((v[:, :4].argmax(1) == cell).sum()) for v in observed],
            )
        result.append(dict(truth=np.bincount(cell, minlength=4).tolist(), by_mode=modes))
    return result


def audit():
    pre = before.verify_decisions()
    _, folded = after.locked()
    grid = controls.recover()
    data = events.run(True)
    rows = data["route"]
    check(
        len(set(r["parent"] for r in rows)) == 3 and len(group(rows, "across")) == 126,
        "Missing group",
    )
    stats = posterior(rows, data["old"], folded)
    first = early(rows, pre, grid)
    check(
        stats["station"]["joint"]["repeats"]["common_station"]["ties"]
        == stats["station"]["joint"]["repeats"]["discordant"],
        "Station-only shortcut",
    )
    return dict(
        events=digest(events.TRUTH),
        before=digest(before.DECISIONS),
        after=digest(after.POST),
        crossings=digest(controls.CROSSED),
        credit="Offline factual release diagnostic only",
        route=len(rows),
        post=stats,
        reset=first,
        grip=grip(rows, folded),
        motion=False,
        seating=False,
        revision=False,
    )


def show(data):
    for name, row in data["post"].items():
        q = row["joint"]
        print(
            "Post",
            name,
            round(q["brier"], 5),
            q["across"]["factual"]["credit"],
            q["repeats"]["factual"]["credit"],
            q["repeats"]["common_station"]["credit"],
            q["secondary"]["common_station"]["credit"],
        )
    for law, row in data["reset"].items():
        for mode, q in row["bilinear"].items():
            print(
                "Reset",
                law,
                mode,
                round(q["brier"], 5),
                q["across"]["factual"]["credit"],
                q["repeats"]["factual"]["credit"],
                q["repeats"]["common_station"]["credit"],
                q["versus_vision"],
                q["choice"]["within_rack_variation"],
            )
    print(
        "Grips",
        [(k, round(np.mean([s["by_mode"][k]["brier"] for s in data["grip"]]), 5)) for k in NAMES],
    )


if __name__ == "__main__":
    result = audit()
    if FILE.exists():
        check(FILE.read_bytes() == serial(result), "Metric drift")
    else:
        publish(FILE, result)
    show(result)
