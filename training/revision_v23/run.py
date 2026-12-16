"""Separate single-use analysis stages. No collection, admission, or training path."""

import sys, time
from training.revision_v22.contracts import check, digest
from training.revision_v226_camera.readout import signed
from . import registration as reg, protocol as host, lineage, forecast, observe, motors, analysis


def run(stage, replay=False):
    if stage == "register":
        host.register()
        return
    if stage == "close":
        lineage.close()
        return
    t = host.bound()
    check(signed(lineage.LINE)["stamp"] > t, "Late protocol")
    rows, b = lineage.opened(reg.ROLE, deep=stage == "verify")
    if stage == "verify":
        reg.previous.validate()
        forecast.frozen(rows)
        analysis.run(rows, b, True)
        from . import external

        external.run(rows, b, True)
        print("Verified source census, forecasts, sensor and external results")
        return
    phases = {
        "starts": forecast.starts,
        "predict": forecast.predict,
        "rank": forecast.rank,
        "observe": observe.run,
        "motors": motors.run,
        "analysis": analysis.run,
    }
    if stage == "grade":
        check(analysis.FILE.exists(), "Results not signed")
        from . import external

        phases["grade"] = external.run
    check(stage in phases, "Unexpected stage")
    phases[stage](rows, b, replay)


if __name__ == "__main__":
    check(
        len(sys.argv) in (2, 3) and (len(sys.argv) == 2 or sys.argv[2] == "--replay"),
        "Use STAGE [--replay]",
    )
    t = time.monotonic()
    run(sys.argv[1], len(sys.argv) == 3)
    print(sys.argv[1], "finished", round(time.monotonic() - t, 2), flush=True)
