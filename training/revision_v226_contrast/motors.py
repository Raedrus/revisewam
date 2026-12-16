"""Exact legacy P1 actor replay against the independent setter and readback records."""

import numpy as np
from training.revision_v2.handoff import arrival
from training.revision_v2.replay import camera, unpack
from training.revision_v2.sensors import images, pickup_frame
from training.revision_v21 import executor, instrument
from training.revision_v21.journal import consumed
from training.revision_v22.clearance_replay import written
from training.revision_v22.contracts import check, load, digest
from training.revision_v226_camera.readout import signed
from training.revision_v226_support.motors import latency
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.contracts import STRIDE
from training.revision_v22.contracts import PANEL
from . import registration as reg, capture, lineage, observe, protocol as host
from .registration import base as t

FILE = reg.REPORT / "motors.json"


def verify_trial(f, row, actor, observed):
    check(consumed(f, row, digest(reg.SIGN)), "Missing or substituted start")
    m = unpack(f / "motion.npz")
    info = load(f / "outcome.json")
    cmd = load(f / "command.json")
    u = written(f, m)
    crops = unpack(f / "images.npz")["crops"]
    check(
        info["actor"] == actor.identity == load(t.AUTH)["actor"]
        and info["role"] == row["role"] == reg.ROLE
        and info["bundle"] == load(t.AUTH)["bundle"]
        and row["arm"] == info["arm"] == "P1"
        and cmd["goal"] == row["goal"]
        and info["source"] == cmd["source"] == "actor"
        and not info["assistance"]
        and not info["engineered_control"]
        and len(u) == info["ticks"]
        and np.array_equal(m["initial"][-1], m["q"][0]),
        "Different motion source",
    )
    for name, tick in info["boundaries"].items():
        ws, wr = [camera(f / (name + "-" + key + ".png")) for key in ("workspace", "wrist")]
        check(
            tick in m["frames"]
            and np.array_equal(images(ws, wr), crops[np.searchsorted(m["frames"], tick)]),
            "Exposure mismatch",
        )
        if name == "start":
            pos, axis = pickup_frame(ws, wr, m["q"][0])
            check(
                tick == 0
                and np.array_equal(pos, cmd["local"]["tab_xyz"])
                and np.array_equal(axis, cmd["local"]["tab_axis"]),
                "Different grasp localization",
            )
        if name == "arrival":
            check(arrival(wr, m["q"][tick]) == info["arrived"], "Different handoff")
    log = np.fromfile(f / "motor.bin", executor.LOG)
    stage = None
    for (p, pixel, applied), r in zip(instrument.packets(f, m, info, cmd, crops), log, strict=True):
        if stage != p.stage:
            check((stage, p.stage) in ((None, 0), (0, 1), (1, 2)), "Unexpected invocation")
            stage, count = p.stage, 0
            if stage == 2:
                check(
                    info["arrived"] is True and p.tick == info["boundaries"]["arrival"],
                    "Invalid entry",
                )
        if p.stage == 0:
            check(p.goal.tobytes().hex() == observed["goal"], "Wrong decoded grasp")
        raw, key = actor.predict(p, pixel, "P1")
        check(
            key == r["sha"].tobytes().hex()
            and np.array_equal(raw, r["raw"])
            and p.stage == r["stage"],
            "Isolated P1 diverged",
        )
        target, code, why, count, override = executor.guarded(p.q[-1], raw, stage, "P1", count)
        check(
            not override
            and not r["override"]
            and np.array_equal(target, r["target"])
            and why == r["reason"]
            and applied == (code != 2 and count < 5)
            and (not applied or np.array_equal(target, u[p.tick])),
            "Different issued target",
        )
    hold = int((m["stage"] == 3).sum())
    check(
        (info["status"] == "withdrawn" and hold == 45 and np.all(u[-45:] == u[-46]))
        or (info["status"] != "withdrawn" and hold == 0),
        "Incorrect settlement",
    )
    expected = sorted(set(range(0, len(u) - hold + 1, STRIDE)) | set(info["boundaries"].values()))
    check(
        m["frames"].tolist() == expected and len(expected) == len(crops),
        "Capture schedule mismatch",
    )
    vetoes = len(log) - (len(u) - hold)
    check(vetoes == int(info["status"].startswith("abort_")), "Unexplained proposals")
    repeated = [i for i in range(1, len(crops)) if np.array_equal(crops[i], crops[i - 1])]
    return dict(
        vetoes=vetoes,
        frames=len(crops),
        repeated=repeated,
        slot=f.name,
        seal=digest(f / "seal.json"),
        calls=len(log),
        written=len(u),
        status=info["status"],
        grasp=int((m["stage"] == 0).sum()),
        carry=int((m["stage"] == 1).sum()),
        place=int((m["stage"] == 2).sum()),
        hold=hold,
        invoked=bool(np.any(log["stage"] == 2)),
    )


def run(rows, b, replay=False):
    import cv2

    cv2.setNumThreads(1)
    data = signed(observe.FILE)
    entries = []
    calls, intervals, elapsed = [], [], []
    with t.bank() as (actor, judge):
        for i, (row, obs) in enumerate(zip(rows, data["records"], strict=True)):
            k = row["slot"]
            check(obs["slot"] == k and b.sources[k].payload == obs["source"], "Changed motion role")
            if b.sources[k].state == "interrupted":
                entries.append(
                    dict(
                        slot=k,
                        status="interrupted",
                        calls=0,
                        grasp=0,
                        carry=0,
                        place=0,
                        hold=0,
                        written=0,
                        vetoes=0,
                        frames=0,
                        repeated=[],
                    )
                )
                continue
            folder = lineage.recorded(row)
            trace = verify_trial(folder, row, actor, obs)
            note = signed(capture.receipt(folder, capture.BLIND))
            response = t.read_rgb(folder, trace["status"], judge)
            check(
                all(response[j] == note[j] for j in response)
                and response["answer"] == obs["rgb"]
                and trace["status"] == obs["status"]
                and trace["seal"] == obs["source"],
                "Inconsistent review",
            )
            timings = signed(capture.receipt(folder, capture.FINAL))
            turns = timings["ticks"]
            check(
                len(turns) == trace["written"]
                and all(timings["begin"] < p < q < timings["end"] for p, q in turns),
                "Invalid intervals",
            )
            n = trace["written"] - trace["hold"]
            intervals.extend(np.diff([x for x, _ in turns[:n]]).tolist())
            elapsed.append(timings["end"] - timings["begin"])
            calls.extend(np.fromfile(folder / "motor.bin", executor.LOG)["ns"].tolist())
            entries.append(trace)
            if (i + 1) % 14 == 0:
                print("Verified actor and reviewer", i + 1, flush=True)
    counts = {
        k: sum(m[k] for m in entries)
        for k in ("calls", "vetoes", "written", "grasp", "carry", "place", "hold", "frames")
    }
    body = dict(
        observations=digest(observe.FILE),
        entries=entries,
        counts=counts,
        intervals=latency(intervals),
        policy=latency(calls),
        attempt=latency(elapsed),
    )
    host.write(FILE, body, data["stamp"], replay)
    print("Motor audit", counts, flush=True)
