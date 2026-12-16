"""Historical fit role only. Rebuild the five sensor inputs and two events independently."""

from pathlib import Path
import cv2
import numpy as np
import torch

from training.revision_v2 import features
from training.revision_v2.replay import camera
from training.revision_v2.sensors import resize
from training.revision_v22.contracts import ROOT, check, digest, load, serial, verify
from training.revision_v22 import joint_audit
from training.revision_v22.events import Scope, SKILLS, reduce_events
from training.revision_v225 import sensors
from training.revision_v226 import provenance as prov
from training.revision_v226_integration.station_replay import index
from .model import SHAPES

DIR = Path(__file__).resolve().parent
PLAN = ROOT / "plans/revision-v226-release-diagnostic.json"
REPORT = ROOT / "reports/revision-v226-release-20261216"
SOURCE = REPORT / "source.json"


def eligibility():
    # The historical training role and all roster links were fixed before these diagnostics.
    rows = index("B_old_fit")
    check(
        len(rows) == 56
        and len(set(x["slot"] for x in rows)) == 56
        and all(x["role"] == "B_old_fit" for x in rows),
        "Only the complete placement fit role",
    )
    rows = sorted(rows, key=lambda x: x["slot"])
    groups = sorted(set(r["parent"] for r in rows))
    check(len(groups) == 4, "Parent identity")
    folds = []
    for g in groups:
        held = [i for i, r in enumerate(rows) if r["parent"] == g]
        fit = [i for i, r in enumerate(rows) if r["parent"] != g]
        check(len(held) == 14 and len(fit) == 42 and not set(held) & set(fit), "Incomplete fold")
        folds.append(dict(parent=g, fit=fit, held=held))
    return rows, folds


def execution(r):
    folder = prov.OUT / "practice" / r["slot"]
    check(digest(folder / "seal.json") == r["source"], "Unexpected execution")
    seal = load(folder / "seal.json")
    verify(
        folder,
        {
            name: seal[name]
            for name in ("motion.npz", "outcome.json", "start-workspace.png", "arrival-wrist.png")
        },
    )
    info = load(folder / "outcome.json")
    check(
        info["role"] == "B_old_fit"
        and info["source"] == "actor"
        and not info["assistance"]
        and not info["engineered_control"]
        and info["arrived"],
        "Unverified entry",
    )
    with np.load(folder / "motion.npz", allow_pickle=False) as z:
        motion = {k: z[k] for k in ("q", "stage", "targets", "initial")}
    inv = joint_audit.turns(motion, info)
    e = reduce_events(
        Scope(SKILLS, True),
        inv,
        motion["q"],
        motion["targets"],
        joint_audit.termination(info["status"]),
        "u",
    )
    check(
        e.S.value is None
        and e.A.value is True
        and e.O.value is not None
        and (e.W.value is not None) == e.O.value,
        "Ineligible sensor evidence",
    )
    y = np.array([float(e.O.value), np.nan if e.W.value is None else float(e.W.value)], dtype="<f4")
    t = info["boundaries"]["arrival"]
    history = np.vstack((motion["initial"][:-1], motion["q"]))[t : t + 5]
    return folder, history, y


@torch.inference_mode()
def rebuild(rows):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    net = features.dino()
    data = []
    for r in rows:
        folder, history, y = execution(r)
        crop = resize(camera(folder / "arrival-wrist.png"), (384, 307, 896, 538))
        h = sensors.hand(crop, history, features.patches(net, crop[None])[0])
        v = sensors.fixture(net, camera(folder / "start-workspace.png"))
        p = prov.OUT / "packets/B_old_fit" / (r["slot"] + ".pt")
        check(digest(p) == r["sha"], "Stale packet")
        old = torch.load(p, weights_only=True, map_location="cpu")
        check(
            old["admitted"] and np.array_equal(old["target"].numpy(), y, equal_nan=True),
            "Label mismatch",
        )
        measured = (*h, *v)
        check(
            all(
                x.dtype == torch.float32 and x.shape == shape and torch.equal(x, archived)
                for x, archived, shape in zip(
                    measured, (*old["hand"], *old["fixture"]), SHAPES, strict=True
                )
            ),
            "Sensor mismatch",
        )
        data.append((b"".join(x.contiguous().numpy().tobytes() for x in measured), y))
    return data


def receipt(rows, folds, data):
    return dict(
        dino=features.DINO_SHA,
        source_role="B_old_fit",
        sha=digest(prov.PRIOR / "index-B_old_fit.json"),
        inputs=[
            dict(
                slot=r["slot"],
                parent=r["parent"],
                raw=r["source"],
                packet=r["sha"],
                observation=digest(x),
                event=digest(y.tobytes()),
            )
            for r, (x, y) in zip(rows, data, strict=True)
        ],
        folds=folds,
        reproduced_inputs=5 * len(rows),
        reproduced_event_pairs=len(rows),
    )


if __name__ == "__main__":
    rows, folds = eligibility()
    samples = rebuild(rows)
    print(
        "Reconstructed",
        len(samples),
        "blind sensor packets",
        digest(serial(receipt(rows, folds, samples))),
    )
