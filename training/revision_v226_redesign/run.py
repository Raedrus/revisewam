"""Stage runner for the signed development study. Never launches the simulator."""

import sys
import time
from training.revision_v22.contracts import check, load, serial, digest
from training.revision_v226_camera.readout import signed
from . import lineage, protocol as host, registration as reg, metrics, evaluate, motors, shadow


def register():
    host.register()
    shadow.register()
    host.bound()
    print("Locked protocols", digest(host.FIT), digest(shadow.SCOPE))


def collect_check():
    host.bound()
    authority = signed(shadow.SCOPE)
    check(
        authority.pop("stamp") > signed(host.FIT)["stamp"] and authority == shadow.definition(),
        "Changed shadow readout",
    )
    lineage.close()


def verify():
    reg.previous.validate()
    lineage.opened(lineage.FIT, deep=True)
    original = signed(host.PACKETS)
    for arm, proof, _ in host.packages():
        check(original["cohorts"][arm] == proof, "Different optimizer roster")
    host.require_training()
    rows, _ = host.slots(lineage.TEST)
    _, pred, _ = evaluate.locked(rows)
    check(
        signed(shadow.FILE)["forecasts"] == digest(evaluate.PRED)
        and pred["stamp"] < signed(shadow.FILE)["stamp"] < signed(evaluate.POST)["stamp"]
        and signed(motors.FILE)["test"] == digest(evaluate.POST),
        "Missing pre-reveal controls or audit",
    )
    metrics.run(replay=True)
    print("Verified chronological source, fit, and forecast commitments")


STAGES = {
    "register": register,
    "close": collect_check,
    "practice": host.practice,
    "train": host.train,
    "transfer": evaluate.extract,
    "forecast": evaluate.infer,
    "shadow": shadow.run,
    "observe": evaluate.open_hands,
    "metrics": metrics.run,
    "motors": motors.replay,
    "verify": verify,
}


if __name__ == "__main__":
    check(len(sys.argv) == 2 and sys.argv[1] in STAGES, "Unknown stage")
    t = time.monotonic()
    STAGES[sys.argv[1]]()
    print(sys.argv[1], "finished", round(time.monotonic() - t, 2), flush=True)
