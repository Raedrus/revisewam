"""Audit every motion against the actual prior policy. Separate from training and scoring."""

import time
import cv2
import numpy as np
from training.revision_v21.executor import LOG
from training.revision_v2.replay import unpack
from training.revision_v22.contracts import check, load, digest
from training.revision_v225.practice import motor
from training.revision_v226_support.motors import check_targets, latency
from training.revision_v226_camera.readout import signed
from . import lineage, registration as reg, protocol as host, evaluate

FILE = reg.REPORT / "motors.json"


def replay(again=False):
    cv2.setNumThreads(1)
    cfg = reg.config()
    entries = []
    intervals = []
    calls = []
    with motor() as actor:
        for role in (lineage.FIT, lineage.TEST):
            rows, b = host.slots(role)
            obs = signed(host.HANDS)["records"] if role == lineage.FIT else evaluate.observed(rows)
            for i, (r, z) in enumerate(zip(rows, obs, strict=True)):
                f = lineage.recorded(r)
                src = b.sources[r["slot"]]
                check(r["slot"] == z["slot"] and src.payload == z["source"], "Outside scope")
                if src.state == "interrupted":
                    entries.append(
                        dict(
                            slot=r["slot"],
                            source=src.payload,
                            interrupted=True,
                            calls=0,
                            grasp=0,
                            carry=0,
                            vetoed=0,
                        )
                    )
                    continue
                cmd = load(f / "command.json")
                info = load(f / "outcome.json")
                check(
                    cmd["goal"] == r["goal"]
                    and actor.identity == info["actor"] == digest(reg.base.ACTORS)
                    and info["bundle"] == cfg["bundle"]
                    and info["source"] == cmd["source"] == "actor"
                    and not info["assistance"]
                    and not info["engineered_control"]
                    and info["arm"] == "P1",
                    "Wrong motor",
                )
                record = check_targets(f, unpack(f / "motion.npz"), info, cmd, actor)
                check(record["goal"] == z["goal"], "Incompatible physical command")
                entries.append(dict(slot=r["slot"], source=src.payload, **record))
                ticks = load(f / "timing.json")["ticks"]
                check(len(ticks) == record["grasp"] + record["carry"], "Lost timing")
                intervals.extend(np.diff([v[0] for v in ticks]).tolist())
                calls.extend(np.fromfile(f / "motor.bin", LOG)["ns"].tolist())
                if (i + 1) % 14 == 0:
                    print("Motor audit", role, i + 1, flush=True)
    body = dict(
        scope=digest(host.FIT),
        practice=digest(host.HANDS),
        test=digest(evaluate.POST),
        entries=entries,
        written_intervals=latency(intervals),
        model_latency=latency(calls),
        counts={k: sum(r[k] for r in entries) for k in ("calls", "grasp", "carry", "vetoed")},
    )
    host.write(FILE, body, signed(evaluate.POST)["stamp"], again)
    print("Verified", body["counts"], flush=True)


if __name__ == "__main__":
    replay()
