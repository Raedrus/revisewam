"""Post-lock diagnosis of repeatable support effects. Never a source of learning targets."""

from collections import defaultdict
from statistics import median
import time, sys, json
import numpy as np
import torch, cv2
from training.revision_v2 import features
from training.revision_v22.contracts import ROOT, check, load, digest, hashes, serial
from training.revision_v226.boundary import localize
from training.revision_v226_camera.readout import sign, signed
from training.revision_v226_transfer import export
from . import registration as reg, sources, before, measure, results

PLAN = ROOT / "plans/revision-v226-support-visibility.json"
SCOPE = reg.REPORT / "visibility-scope.json"
FILE = reg.REPORT / "visibility.json"


def bindings():
    return hashes(
        [
            PLAN,
            reg.DIR / "visibility.py",
            before.SCOPE,
            measure.LOCK,
            reg.SIGN,
            ROOT / "training/revision_v226/boundary.py",
            ROOT / "training/revision_v2/features.py",
        ]
    )


def register():
    check(not measure.OBS.exists() and not reg.LOCK.exists(), "Already measured")
    sign(SCOPE, dict(files=bindings(), stamp=time.time_ns()))


def contrast(values):
    check(len(values) == 4, "Missing repeat")
    v = np.asarray(values, dtype=float)
    check(np.isfinite(v).all(), "Unmeasured repeat")
    a, b = v[2] - v[0], v[3] - v[1]
    dot = float((a * b).mean())
    square = float(((a * a + b * b) * 0.5).mean())
    error = float((((v[0] - v[1]) ** 2 + (v[2] - v[3]) ** 2) * 0.5).mean())
    ratio = dot / square if square else 0.0
    check(abs(ratio) <= 1 + 1e-12, "Invalid agreement")
    return dict(agreement=ratio, dot=dot, changed_rms=square**0.5, repeat_rms=error**0.5)


def crossed_error(future, y):
    p = np.asarray(future, dtype=float)
    z = np.asarray(y, dtype=float)
    check(
        z.shape == p.shape == (4, 4, 4) and np.isfinite(p).all() and np.isfinite(z).all(),
        "Wrong grip basis",
    )
    dx = p[2:] - p[:2]
    dy = z[2:] - z[:2]
    return dict(
        opposite_repeat=float(((dx - dy[::-1]) ** 2).mean()),
        command=float((dy**2).mean()),
        predicted_size=float((dx**2).mean() ** 0.5),
        measured_size=float((dy**2).mean() ** 0.5),
    )


def visible(o, net, eye):
    pickup = localize(o)
    key = features.patches(net, pickup.views.copy()).flatten().cpu().numpy()
    check(key.shape == (12288,), "Expected two masked views")
    return dict(
        workspace=pickup.views[0],
        wrist=pickup.views[1],
        dino=key,
        projected=eye((key[None],))[0],
        localization_mm=np.array(pickup.center) * 1000.0,
    )


def summarize(records):
    names = sorted(set().union(*(r["contrast"] for r in records)))
    fields = {}
    for name in names:
        rows = [r["contrast"][name] for r in records if name in r["contrast"]]
        fields[name] = dict(
            n=len(rows),
            positive=sum(z["dot"] > 0 for z in rows),
            **{
                k: median(z[k] for z in rows)
                for k in ("dot", "agreement", "repeat_rms", "changed_rms")
            }
        )
    return dict(
        n=len(records),
        fields=fields,
        crossed=(
            {k: float(np.mean([r["error"][k] for r in records])) for k in records[0]["error"]}
            if records
            else None
        ),
    )


def run(again=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    rows, proof, pred = measure.open_panel()
    observed = measure.read(rows)
    cfg = signed(SCOPE)
    check(
        cfg["files"] == bindings()
        and signed(measure.LOCK)["stamp"] < cfg["stamp"] < signed(sources.LINE)["stamp"],
        "Late or changed protocol",
    )
    blocks = signed(results.FILE)["results"]["blocks"]
    normal = []
    for header, raw, _, _ in before.payloads():
        norm, _ = export.restore(raw, json.loads(header))
        normal.append(norm.eye)
    net = features.dino()
    records = []
    for b in blocks:
        ids = b["indices"]
        if (
            not b["match"]["eligible"]
            or not b["accepted"]
            or not all(observed[i]["exact"] for i in ids)
        ):
            continue
        pieces = defaultdict(list)
        for i in ids:
            o = sources.initial(reg.STORE / rows[i]["slot"])
            check(o.key() == proof["records"][i]["observation"], "Image substitution")
            v = visible(o, net, normal[0])
            for eye in normal[1:]:
                check(
                    np.allclose(eye((v["dino"][None],))[0], v["projected"], rtol=0, atol=1e-12),
                    "Fold-specific projection",
                )
            h = observed[i]["hand"]
            y = pred[i][:, :, 1, observed[i]["index"]].mean(1)
            v.update(combined=y, measured=h["codes"], finger_gap_mm=h["gap"])
            if h["optical"]:
                v["z_mm"] = h["optical"]["centre_mm"][2]
            for k, t in v.items():
                pieces[k].append(t)
        records.append(
            dict(
                parent=b["parent"],
                layout=b["layout"],
                goal=b["goal"],
                indices=ids,
                contrast={k: contrast(v) for k, v in pieces.items() if len(v) == 4},
                error=crossed_error(pieces["combined"], pieces["measured"]),
            )
        )
    report = dict(
        scope=digest(SCOPE),
        results=digest(results.FILE),
        rows=records,
        total=summarize(records),
        parents=[summarize([r for r in records if r["parent"] == i]) for i in (0, 1)],
    )
    if not again:
        sign(FILE, dict(stamp=time.time_ns(), report=report))
    check(serial(signed(FILE)["report"]) == serial(report), "Diagnostic drift")
    print("Repeat comparison", report["total"], flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        register()
    else:
        run()
