"""Close unmodified registrations in dependency order. No simulator import or re-execution."""

from pathlib import Path
import sys
import numpy as np
from training.revision_v22.contracts import digest, check, load, publish, serial
from training.revision_v226_camera.readout import signed
from . import registration as reg, recover, sources, continuation, before, measure, results, motors

BINARY = reg.REPORT / "forecasts.bin"
BUDGET = reg.REPORT / "capacity.json"


def capacity():
    cohort = list(reg.prov.assignments().values())
    prior = reg.budget._points(cohort[:11])
    recent = reg.budget._points([*cohort[11:], load(reg.camera.REG)["rows"], load(reg.REG)["rows"]])
    upper = reg.budget.geometric_bound(prior, recent)
    check(
        len(recent) == 91 and len(prior) == 46 and upper["additional_upper_bound"] <= 484,
        "Missing reset exclusion",
    )
    return dict(
        through=reg.NAME,
        old=len(prior),
        recent=len(recent),
        upper=upper,
        retired=2,
        previous=reg.config()["history"],
        head=signed(sources.LINE)["head"],
    )


def write_once(path, data):
    raw = data if isinstance(data, bytes) else serial(data)
    if not path.exists():
        publish(path, raw)
    check(path.read_bytes() == raw, "Archive drift")


def stage(which):
    measure.verify_scope()
    if which == "sources":
        rows, book = reg.registered()
        check(
            not recover.pending(3, rows) and len(list(reg.STORE.iterdir())) == len(rows),
            "Still in progress",
        )
        continuation.close()
        write_once(BUDGET, capacity())
    elif which == "before":
        continuation.run()
        archive()
    elif which == "measure":
        measure.run()
        results.run()
    elif which == "motors":
        motors.run()
    elif which == "verify":
        continuation.authorized(deep=True)
        archive()
        results.run(again=True)
        write_once(BUDGET, capacity())
        print("All sources, forecasts, measurements, denominators and effects verified.")
    else:
        raise ValueError("Unknown closure phase")


def archive():
    rows, _ = continuation.authorized()
    _, arrays = before.locked(rows)
    joined = b"".join(x.astype("<f8").tobytes() for x in arrays if x is not None)
    write_once(BINARY, joined)


if __name__ == "__main__":
    stage(sys.argv[1])
