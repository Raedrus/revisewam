"""Post-commit sensor audit. Measured hand codes and the independent optical fit never reach planning."""

import sys, time
import cv2
import torch
import numpy as np
from training.revision_v2 import features
from training.revision_v2.handoff import arrival
from training.revision_v2.sensors import finger_gap_m, resize, pickup_frame
from training.revision_v2.feedback import lift_ok
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.replay import camera, unpack
from training.revision_v21.hold_reference import reference, Unseen
from training.revision_v22.contracts import check, digest, load, hashes, serial, ROOT, PickupV2
from training.revision_v225.sensors import hand
from training.revision_v226_camera.readout import sign, signed
from training.revision_v226_transfer import reissue, reader, bridge, pickup, protocol as old
from . import registration as reg, sources, before, continuation, recover

PLAN = ROOT / "plans/revision-v226-support-analysis.json"
LOCK = reg.REPORT / "analysis-scope.json"
OBS = reg.REPORT / "hand-measurements.json"


def bindings():
    return hashes(
        [
            PLAN,
            recover.PLAN,
            reg.PLAN,
            reg.REG,
            reg.SIGN,
            before.SCOPE,
            reissue.MODELS,
            *(
                reg.DIR / n
                for n in (
                    "measure.py",
                    "continuation.py",
                    "recover.py",
                    "results.py",
                    "motors.py",
                    "sources.py",
                    "before.py",
                    "predict.py",
                )
            ),
            *(
                ROOT / p
                for p in (
                    "training/revision_v21/hold_reference.py",
                    "training/revision_v21/geometry.py",
                    "training/revision_v21/instrument.py",
                    "training/revision_v2/feedback.py",
                    "training/revision_v2/features.py",
                    "training/revision_v2/handoff.py",
                    "training/revision_v2/sensors.py",
                    "training/revision_v2/control_data.py",
                    "training/revision_v22/clearance_replay.py",
                    "training/revision_v226_release/model.py",
                    "training/revision_v226_transfer/reader.py",
                    "training/revision_v225/sensors.py",
                )
            ),
        ]
    )


def register():
    cfg = load(PLAN)
    check(
        cfg["allocation"] == digest(reg.SIGN)
        and cfg["prediction_scope"] == digest(before.SCOPE)
        and not before.FILE.exists()
        and not reg.LOCK.exists()
        and not OBS.exists(),
        "Results already open",
    )
    sign(
        LOCK,
        dict(
            stamp=time.time_ns(), files=bindings(), readers=[m["hand"] for m in reissue.verified()]
        ),
    )
    check(verify_scope(), "No scope")


def verify_scope():
    body = signed(LOCK)
    check(
        body["stamp"] > signed(before.SCOPE)["stamp"] > load(reg.SIGN)["created"]
        and body["files"] == bindings()
        and body["readers"] == [m["hand"] for m in reissue.verified()],
        "Changed measurement plan",
    )
    return body


def open_panel():
    cfg = verify_scope()
    rows, _ = continuation.authorized()
    proof, pred = before.locked(rows)
    check(cfg["stamp"] < signed(sources.LINE)["stamp"] < proof["stamp"], "Scoring before lock")
    return rows, proof, pred


def encoders():
    return [
        reader.decode_hand((old.OUT / f"hand-{k}.bin").read_bytes())
        for k in range(len(reissue.verified()))
    ]


def read_hand(ws, wr, comparison, history, net, models):
    q = history[-1]
    crop = resize(wr, (384, 307, 896, 538))
    packet = bridge.hand_blob(hand(crop, history, features.patches(net, crop[None])[0]))
    arrays = pickup.hand_arrays(packet, 1)
    codes = np.stack([model(arrays)[0] for model in models])
    check(codes.shape == (4, 4) and np.isfinite(codes).all(), "Invalid observed hand")
    # The reader above never receives the reference-only camera or measurement.
    try:
        data = reference(ws, wr, comparison, q)
        pitch = float(np.rad2deg(np.arcsin(np.clip(data["axis"][2], -1, 1))))
        reason = None
    except Unseen as err:
        data = pitch = None
        reason = str(err)
    return dict(
        packet=digest(packet),
        codes=codes.tolist(),
        gate=arrival(wr, q),
        blackout=arrival(np.zeros_like(wr), q),
        gap=finger_gap_m(q) * 1000.0,
        optical=data,
        reason=reason,
        pitch=pitch,
    )


def measure(r, pre, net, models):
    f = reg.STORE / r["slot"]
    m = unpack(f / "motion.npz")
    info = load(f / "outcome.json")
    cmd = load(f / "command.json")
    original = sources.initial(f)
    check(
        original.key() == pre["observation"]
        and pre["slot"] == r["slot"]
        and cmd["goal"] == r["goal"]
        and cmd["source"] == "actor",
        "Assignment or reset drift",
    )
    xyz, axis = pickup_frame(original.workspace, original.wrist, original.history[-1])
    check(
        np.array_equal(cmd["local"]["tab_xyz"], xyz)
        and np.array_equal(cmd["local"]["tab_axis"], axis),
        "Wrong reset localization",
    )
    index = old.GOALS.index(r["goal"])
    goal = grasp_goal(cmd["local"], PickupV2(*r["goal"])).tobytes().hex()
    exact = pre["known"] and pre["goals"][index] == goal
    bounds = info["boundaries"]
    lift = bounds.get("lift")
    carried = "arrival" in bounds
    ok = lift is not None and bool(lift_ok(m["q"][lift]))
    check(
        0 == bounds["start"]
        and set(bounds) <= {"start", "lift", "arrival", "timeout"}
        and (not carried or ok)
        and all(x in (0, 1) for x in m["stage"]),
        "Invalid intervention",
    )
    result = dict(
        slot=r["slot"],
        seal=digest(f / "seal.json"),
        index=index,
        goal=goal,
        exact=exact,
        xyz=xyz.tolist(),
        axis=axis.tolist(),
        initial_joints=m["q"][0].tolist(),
        lifted=ok,
        status=info["status"],
        completed_carry=carried,
        accepted=False,
        hand=None,
    )
    if carried:
        t = bounds["arrival"]
        check(
            t == len(m["targets"]) and t >= 4 and m["stage"][t - 1] == 1, "Missing terminal CARRY"
        )
        views = [
            camera(f / ("arrival-" + k + ".png")) for k in ("workspace", "wrist", "comparison")
        ]
        measured = read_hand(*views, m["q"][t - 4 : t + 1].copy(), net, models)
        check(
            measured["gate"] is info["arrived"]
            and (measured["gate"] is True) == (info["status"] == "pickup_only"),
            "Original gate drift",
        )
        result.update(hand=measured, accepted=measured["gate"] is True)
    return result


def read(rows):
    proof = signed(OBS)
    check(
        proof["scope"] == digest(LOCK)
        and proof["forecasts"] == digest(before.FILE)
        and proof["stamp"] > signed(before.FILE)["stamp"]
        and [w["slot"] for w in proof["observations"]] == [r["slot"] for r in rows],
        "Changed measurements",
    )
    return proof["observations"]


def run(again=False):
    rows, proof, _ = open_panel()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cv2.setNumThreads(1)
    net = features.dino()
    models = encoders()
    records = []
    incidents = recover.recorded(rows)
    for i, r in enumerate(rows):
        if i in incidents:
            records.append(
                dict(
                    slot=r["slot"],
                    seal=None,
                    index=old.GOALS.index(r["goal"]),
                    exact=False,
                    status="interrupted",
                    completed_carry=False,
                    accepted=False,
                    hand=None,
                    lifted=False,
                    interruption=digest(recover.LEDGER / f"{i:03d}.json"),
                )
            )
        else:
            records.append(measure(r, proof["records"][i], net, models))
        if (i + 1) % 28 == 0:
            print("Measured", i + 1, flush=True)
    if not again:
        sign(
            OBS,
            dict(
                scope=digest(LOCK),
                forecasts=digest(before.FILE),
                observations=records,
                stamp=time.time_ns(),
            ),
        )
    check(serial(read(rows)) == serial(records), "Changed observed grip")


if __name__ == "__main__":
    if sys.argv[1:] == ["register"]:
        register()
    else:
        run()
