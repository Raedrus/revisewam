"""Independently replay learned policies, command guards, boundaries and writes, including vetoes."""

import time
import cv2
import numpy as np
from training.revision_v2.replay import camera, unpack
from training.revision_v2.sensors import pickup_frame, images
from training.revision_v2.feedback import lift_ok
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.contracts import PickupV2, DEST
from training.revision_v21 import executor, instrument
from training.revision_v22.contracts import check, load, digest, serial
from training.revision_v22.clearance_replay import written
from training.revision_v225.practice import motor
from training.revision_v226_camera.readout import sign, signed
from . import sources, registration as reg, before, measure

FILE = reg.REPORT / "motor-replay.json"


def check_targets(folder, m, info, cmd, actor):
    actual = written(folder, m)
    data = np.fromfile(folder / "motor.bin", executor.LOG)
    views = unpack(folder / "images.npz")["crops"]
    n = len(actual)
    check(
        n == info["ticks"]
        and len(data) == n + int(info["status"].startswith("abort_"))
        and len(views) == len(m["frames"])
        and np.array_equal(m["initial"][-1], m["q"][0])
        and np.all(np.isin(m["stage"], (0, 1)))
        and (np.diff(m["stage"]) >= 0).all(),
        "Unverified stage, write or veto",
    )
    ws, wr = camera(folder / "start-workspace.png"), camera(folder / "start-wrist.png")
    xyz, axis = pickup_frame(ws, wr, m["q"][0])
    check(
        np.array_equal(images(ws, wr), views[0])
        and np.array_equal(xyz, cmd["local"]["tab_xyz"])
        and np.array_equal(axis, cmd["local"]["tab_axis"]),
        "Localization changed",
    )
    grasp = grasp_goal(dict(tab_xyz=xyz, tab_axis=axis), PickupV2(*cmd["goal"]))
    destination = np.asarray(DEST, np.float32)
    for name in ("lift", "arrival"):
        t = info["boundaries"].get(name)
        if t is not None:
            f = np.flatnonzero(m["frames"] == t)
            check(
                len(f) == 1
                and np.array_equal(
                    images(
                        camera(folder / (name + "-workspace.png")),
                        camera(folder / (name + "-wrist.png")),
                    ),
                    views[f[0]],
                ),
                "Wrong boundary",
            )
    phase = None
    for (p, pixel, applied), row in zip(
        instrument.packets(folder, m, info, cmd, views), data, strict=True
    ):
        if phase != p.stage:
            check((phase, p.stage) in ((None, 0), (0, 1)), "Unauthorised stage")
            if p.stage == 1:
                check(
                    lift_ok(p.q[-1]) and p.tick == info["boundaries"]["lift"],
                    "No lift before CARRY",
                )
            phase = p.stage
            count = 0
        check(
            p.goal.tobytes() == (grasp if phase == 0 else destination).tobytes(),
            "Different actor argument",
        )
        raw, key = actor.predict(p, pixel, "P1")
        check(
            row["stage"] == phase
            and key == row["sha"].tobytes().hex()
            and raw.tobytes() == row["raw"].tobytes(),
            "Changed proposal",
        )
        target, code, reason, count, override = executor.guarded(p.q[-1], raw, p.stage, "P1", count)
        check(
            not override
            and not row["override"]
            and reason == row["reason"]
            and target.tobytes() == row["target"].tobytes()
            and applied == (code != 2 and count < 5)
            and (not applied or target.tobytes() == actual[p.tick].tobytes()),
            "Guard, override or readback disagreement",
        )
        if applied and code == 1:
            check(p.tick + 1 == info["boundaries"][("lift", "arrival")[p.stage]], "Event mismatch")
    return dict(
        calls=len(data),
        grasp=int((m["stage"] == 0).sum()),
        carry=int((m["stage"] == 1).sum()),
        vetoed=len(data) - n,
        targets=digest(actual.tobytes()),
        goal=grasp.tobytes().hex(),
    )


def latency(x):
    a = np.asarray(x, dtype=float) / 1e6
    check(a.ndim == 1 and (a > 0).all() and np.isfinite(a).all(), "Missing timing")
    return dict(
        n=len(a),
        p50_ms=float(np.median(a)),
        p95_ms=float(np.percentile(a, 95)),
        p99_ms=float(np.percentile(a, 99)),
        late=int((a > 1000 / 30).sum()),
    )


def run(again=False):
    rows, _, _ = measure.open_panel()
    cv2.setNumThreads(1)
    stamps = []
    calls = []
    intervals = []
    elapsed = 0
    cfg = reg.config()
    incidents = measure.recover.recorded(rows)
    with motor() as actor:
        for i, r in enumerate(rows):
            if i in incidents:
                stamps.append(
                    dict(slot=r["slot"], interrupted=True, calls=0, grasp=0, carry=0, vetoed=0)
                )
                continue
            f = reg.STORE / r["slot"]
            cmd = load(f / "command.json")
            info = load(f / "outcome.json")
            check(
                cmd["goal"] == r["goal"]
                and actor.identity == info["actor"] == digest(reg.base.ACTORS)
                and info["source"] == cmd["source"] == "actor"
                and info["bundle"] == cfg["bundle"]
                and not info["assistance"]
                and not info["engineered_control"]
                and info["arm"] == "P1",
                "Unauthorized skill",
            )
            record = check_targets(f, unpack(f / "motion.npz"), info, cmd, actor)
            stamps.append(dict(slot=r["slot"], seal=digest(f / "seal.json"), **record))
            timing = load(f / "timing.json")
            elapsed += timing["ended"] - timing["begun"]
            ticks = timing["ticks"]
            check(len(ticks) == record["grasp"] + record["carry"], "Missing interval")
            intervals.extend(np.diff([t[0] for t in ticks]).tolist())
            calls.extend(np.fromfile(f / "motor.bin", executor.LOG)["ns"].tolist())
            if (i + 1) % 14 == 0:
                print("Replayed", i + 1, flush=True)
    body = dict(
        lock=digest(measure.LOCK),
        prediction=digest(before.FILE),
        rows=stamps,
        elapsed_s=elapsed / 1e9,
        command_intervals=latency(intervals),
        policy=latency(calls),
        counts={
            name: sum(x[name] for x in stamps) for name in ("calls", "grasp", "carry", "vetoed")
        },
    )
    if not again:
        sign(FILE, dict(body, stamp=time.time_ns()))
    receipt = signed(FILE)
    check(
        receipt.pop("stamp") > signed(before.FILE)["stamp"] and body == receipt,
        "Inconsistent motor replay",
    )
    print("Verified", body["counts"], flush=True)


if __name__ == "__main__":
    run()
