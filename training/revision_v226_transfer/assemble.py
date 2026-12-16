"""Package the registered primary computation without passing query data to the learner."""

import json
import time
from training.revision_v22.contracts import digest, serial, check, hashes
from training.revision_v226_camera.readout import sign, signed
from .protocol import REPORT, DIR, OUT, cache, process
from . import reissue, bridge, export, stable

BUNDLE = REPORT / "runtime-weights.json"


def inputs():
    return hashes(
        [
            DIR / "assemble.py",
            DIR / "export.py",
            DIR / "stable.py",
            stable.PLAN,
            stable.FILE,
            bridge.LOCK,
            bridge.PRED,
            reissue.MODELS,
        ]
    )


def run(replay=False):
    weights = reissue.verified()
    data, _, meta = bridge.inputs()
    check(meta == signed(bridge.LOCK)["partition"], "A population drift")
    rows = []
    for k, m in enumerate(weights):
        expected, _ = bridge.predictions(k)
        with process("export") as pipe:
            check(pipe.recv_bytes(5) == b"READY", "Missing A service")
            for x in [(OUT / f"hand-{k}.bin").read_bytes(), *data]:
                pipe.send_bytes(x)
            trace = json.loads(pipe.recv_bytes(100000))
            check(trace == expected, "A optimizer replay drift")
            raw = pipe.recv_bytes(export.LENGTH)
        export.restore(raw, trace)
        rows.append(
            dict(
                sha=cache(OUT / f"runtime-{k}.bin", raw),
                state=m["state"],
                survival=trace["transport"],
                basis=trace["basis"],
                standard=trace["standard"],
                seeds=trace["seeds"],
            )
        )
        print("Verified frozen A models", k, flush=True)
    result = dict(files=inputs(), folds=rows)
    if not replay:
        sign(BUNDLE, dict(result, stamp=time.time_ns()))
    saved = signed(BUNDLE)
    check(
        saved.pop("stamp") > signed(bridge.PRED)["stamp"] and saved == result,
        "Runtime seal changed",
    )


if __name__ == "__main__":
    run()
