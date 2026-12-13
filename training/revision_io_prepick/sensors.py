"""Construct distances and rankings before the outcome join. No execution images."""
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.spatial.distance import pdist, squareform
from training.rack_skills import localize_rack_scene
from training.revision_forecast.predict import models, infer, enc, named_hashes
from training.revision_sliding.sensors import start
from training.revision_sliding.audit import camera, no_files
from training.revision_study.receipts import verify, digest, write
from training.revision_qualification.protocol import ROOT, read, require
from .metrics import MODELS, VIEWS, GEOMETRY

HERE = Path(__file__).resolve().parent
OUT = ROOT/"outputs/revision-io-prepick-20261213-v1"
REPORT = ROOT/"reports/revision-io-prepick-20261213"
BANKS = dict(current=ROOT/"outputs/revision-io-step90-20261213-v1",
             earlier=ROOT/"outputs/revision-io-repeat-20261212-v1")
PLAN = ROOT/"plans/revision-io-prepick.md"


def lock():
    files = [PLAN, HERE/"metrics.py", HERE/"sensors.py", HERE/"grade.py",
             REPORT/"parent-v1.17.sha256", ROOT/"training/revision_forecast/predict.py",
             ROOT/"training/revision_sliding/sensors.py", ROOT/"training/revision_encoders/features.py",
             ROOT/"training/rack_skills.py"]
    for bank in BANKS.values():
        files.extend(bank/k for k in ("decisions.sha256.json", "issued.json", "evaluated.sha256.json"))
    write(OUT/"protocol.json", {str(f.relative_to(ROOT)):digest(f) for f in files})


def inputs():
    data = {}
    for key, bank in BANKS.items():
        index = read(bank/"decisions.sha256.json")
        ids = sorted(k.split("/")[1] for k in index if k.startswith("starts/") and k.endswith("/receipt.json"))
        require(len(ids) == (24 if key=="current" else 16), "Missing starts")
        for sid in ids:
            path = bank/"starts"/sid
            require(sid not in data and digest(path/"receipt.json") == index[f"starts/{sid}/receipt.json"],
                    "Duplicate or changed start")
            files = read(path/"receipt.json")
            verify(path, {k:files[k] for k in ("start-workspace.png", "start-wrist.png", "encoders.npz")})
            with np.load(path/"encoders.npz", allow_pickle=False) as a:
                q = a["q_start"].copy()
            data[sid] = (camera(path/"start-workspace.png"), camera(path/"start-wrist.png"), q)
    return data


def observe(ws, wr, q, bundle, net):
    obs = start(ws, wr, q)
    loc = localize_rack_scene(ws, wr, q)
    axis = loc["tab_axis"] / np.linalg.norm(loc["tab_axis"])
    pos = loc["tab_xyz"] * 1000.
    ends = np.stack([pos[:2]-45*axis, pos[:2]+45*axis])
    points = np.column_stack((ends, np.repeat(pos[2], 2)))
    grid = enc.extract(net, obs.ws_pickup[None])[0]
    result = infer(bundle, net, obs)
    base = []
    for s in range(3):
        x = [t.expand(3, *t.shape) for t in (obs.ws_pickup, obs.wr_start, obs.q_start, obs.tip_start)]
        base.append(bundle[s][0].teacher.base.encode_start(*x)[0].flatten().cpu().numpy())
    vectors = dict(workspace=obs.ws_pickup.numpy(), wrist=obs.wr_start.numpy(), joints=q,
                   endpoints=points, dino=grid.numpy(), base=np.stack(base),
                   both=np.stack([obs.ws_pickup.numpy(), obs.wr_start.numpy()]))
    scalars = dict(zip(GEOMETRY, map(float, [*pos, np.degrees(np.arctan2(axis[1],axis[0]))]), strict=True))
    choices = {}
    for key, source, arm in zip(MODELS, ("panel", "forecasts"), ("incumbent", "aware"), strict=True):
        ranks = [result[source][str(s)][arm] for s in range(3)]
        require(all(r["commands_mm"] == [-12,12,32] for r in ranks), "Command order")
        margins = [r["weighted"][1]-r["weighted"][2] for r in ranks]
        scalars[key] = float(np.mean(margins))
        choices[key] = dict(margins=margins, picks=[r["choices"]["weighted"] for r in ranks])
        vectors[key+"_code"] = np.array([r["code"][1:3] for r in ranks])
    return result, vectors, dict(scalars=scalars, choices=choices)


@torch.no_grad()
def run(reverse):
    verify(ROOT, read(OUT/"protocol.json"))
    data = inputs()
    keys = sorted(data)
    bundle, net = models(), enc.vit()
    initial = named_hashes(net)
    enc.extract(net, torch.zeros(1,3,128,128))
    records, vectors, predictions = {}, {}, {}
    for sid in (keys[::-1] if reverse else keys):
        with no_files():
            predictions[sid], vectors[sid], records[sid] = observe(*data[sid], bundle, net)
    require(initial == named_hashes(net), "Backbone changed")
    for e, head, _ in bundle.values():
        head.check()
        e.assert_frozen()
    expected = {k:r for bank in BANKS.values() for k,r in read(bank/"issued.json").items()}
    require(predictions == expected, "Legacy ranking replay differs")
    dist = {}
    for k in VIEWS:
        a = np.stack([vectors[sid][k].flatten() for sid in keys]).astype(float)
        require(np.isfinite(a).all(), "Invalid feature")
        dist[k] = squareform(pdist(a, "euclidean")).tolist()
    record = dict(ids=keys, records=records, distances=dist)
    path = OUT/"sensors.json"
    if reverse:
        require(record == read(path), "Order dependence")
        write(OUT/"sensor-lock.json", {p.name:digest(p) for p in [path, OUT/"protocol.json"]})
    else:
        write(path, record)
    print("Exact ranking replay", len(keys), "starts, reverse", reverse, digest(path))


if __name__ == "__main__":
    if sys.argv[1:] == ["lock"]:
        lock()
    elif sys.argv[1:] in (["extract"], ["reverse"]):
        run(sys.argv[1] == "reverse")
    else:
        raise ValueError("Expected lock, extract or reverse")
