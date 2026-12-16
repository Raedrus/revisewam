"""Cross-rack consistency check on locked forecasts. No extra training or sampling."""

from statistics import median
from collections import defaultdict
import time
import numpy as np
from training.revision_v22.contracts import ROOT, check, digest, hashes, serial
from training.revision_v226_camera.readout import signed
from . import (
    registration as reg,
    protocol as host,
    lineage,
    evaluate,
    inputs,
    metrics,
    codec,
    visual,
)

PLAN = ROOT / "plans/revision-v226-redesign-diagnostic.json"
SCOPE = reg.REPORT / "diagnostic-scope.json"
FILE = reg.REPORT / "repeatability.json"


def definition():
    return dict(files=hashes([PLAN, reg.DIR / "diagnostic.py", host.FIT, reg.SIGN]))


def register():
    check(not reg.LOCK.exists() and not host.PACKETS.exists(), "Late diagnosis")
    host.write(SCOPE, definition(), signed(host.FIT)["stamp"], False)


def agreement(a, b):
    denom = float((a * a + b * b).mean())
    return 2 * float((a * b).mean()) / denom if denom else 0.0


def descriptor(data, projectors):
    z = inputs.decode(data)
    key, height, _, _ = visual.unpack(z)
    out = {"dino": key[0].astype(float), "rgb_height": height[0].astype(float)}
    for d, model in projectors.items():
        v = model.encode(z[:1])[0, 0].astype(float)
        out[d + "_G"] = v[2:6]
        out[d + "_P"] = v[6:10]
    return out


def run(replay=False):
    m = signed(SCOPE)
    check(
        m.pop("stamp") < signed(lineage.LINE)["stamp"] and m == definition(),
        "Late or changed control",
    )
    result = signed(metrics.FILE)
    rows, _ = host.slots(lineage.TEST)
    obs = evaluate.observed(rows)
    pre, p, (codes, _, prior) = evaluate.locked(rows)
    projectors = {d: codec.decode(host.path(d).read_bytes()).projection for d in host.DIETS}
    means = metrics.means()
    groups = defaultdict(dict)
    for rec in result["results"]["pairs"]:
        if not rec["matched"]:
            continue
        views = []
        for i in (rec["free"], rec["flat2"]):
            j = rec["command"]
            k = p["entries"][i]["position"]
            v = descriptor(inputs.prefix(rows[i], pre["records"][i]), projectors)
            v["observed"] = np.asarray(obs[i]["code"], float)
            hypotheses = metrics.append_controls(codes[k, :, j], means[:, j], prior[k, j]).mean(2)
            for b, d in enumerate(host.DIETS):
                for h, name in enumerate(metrics.NAMES):
                    v[d + "/" + name] = hypotheses[b, :, h]
            views.append(v)
        groups[rec["parent"], rec["command"]][rec["layout"]] = {
            k: views[1][k] - a for k, a in views[0].items()
        }
    values = []
    for (g, j), row in sorted(groups.items()):
        if set(row) != {"IO", "OI"}:
            continue
        left, right = row["IO"], row["OI"]
        same = {name: agreement(left[name], right[name]) for name in left}
        loss = {
            name: 0.5
            * float(
                (
                    (left[name] - right["observed"]) ** 2 + (right[name] - left["observed"]) ** 2
                ).mean()
            )
            for name in left
            if "/" in name
        }
        values.append(dict(parent=g, command=j, agreement=same, loss=loss))
    families = sorted({z["parent"] for z in values})
    summary = {}
    if values:
        for name in values[0]["agreement"]:
            scores = [z["agreement"][name] for z in values]
            summary[name] = dict(
                positive=sum(y > 0 for y in scores),
                median=median(scores),
                error=(
                    float(
                        np.mean(
                            [
                                np.mean([z["loss"][name] for z in values if z["parent"] == g])
                                for g in families
                            ]
                        )
                    )
                    if "/" in name
                    else None
                ),
            )
    body = dict(
        scope=digest(SCOPE),
        primary=digest(metrics.FILE),
        n=len(values),
        max_groups=28,
        summary=summary,
        items=values,
    )
    host.write(FILE, body, result["stamp"], replay)
    print("Cross-rack control", len(values))


if __name__ == "__main__":
    run()
