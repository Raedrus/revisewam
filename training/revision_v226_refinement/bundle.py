"""Isolated predictor export and scope records. No target data enters the replayed training call."""

from contextlib import contextmanager
from multiprocessing import Pipe
import json, os, subprocess, sys
from training.revision_v22.contracts import ROOT, digest, hashes, load, check, serial
from training.revision_v226_camera.readout import signed
from training.revision_v226_transfer import bridge, protocol as old, dispatch as original, export
from . import pack, study, menus

PLAN = ROOT / "plans/revision-v226-refinement-replay.json"
FILE = study.REPORT / "bundle.json"


@contextmanager
def worker(name, gpu=False):
    check((name, gpu) in (("pack", False), ("runtime", True)), "Unknown executable")
    host, child = Pipe()
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    job = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "training.revision_v226_refinement." + name,
            str(child.fileno()),
        ],
        cwd=ROOT,
        env=env,
        pass_fds=(child.fileno(),),
    )
    child.close()
    try:
        check(host.poll(150), "Worker unavailable")
        yield host
    finally:
        host.close()
        try:
            rc = job.wait(timeout=30)
        except subprocess.TimeoutExpired:
            job.kill()
            job.wait()
            raise
    check(rc == 0, "Export or runtime failure")


def normals(norm):
    return digest(
        b"".join(x.tobytes() for x in (*norm.eye.means, *norm.eye.basis, norm.mean, norm.slope))
    )


def bindings():
    return hashes(
        [
            PLAN,
            study.FIT,
            menus.RESULT,
            study.HERE / "pack.py",
            study.HERE / "bundle.py",
            old.DIR / "runtime.py",
            old.DIR / "dispatch.py",
            old.DIR / "export.py",
        ]
    )


def run(again=False):
    check(load(PLAN)["parent"] == digest(menus.RESULT), "Registration mismatch")
    parts, _, manifest = bridge.inputs()
    check(manifest == signed(bridge.LOCK)["partition"], "Unrecognized cohort")
    out = []
    for k, (proof, weights, _) in enumerate(original.payloads()):
        info, _ = study.get(k)
        with worker("pack") as pipe:
            check(pipe.recv_bytes(5) == b"READY", "Replay unavailable")
            inputs = [(old.OUT / f"hand-{k}.bin").read_bytes(), *parts]
            for x in inputs:
                pipe.send_bytes(x)
            record = json.loads(pipe.recv_bytes(100000))
            raw = pipe.recv_bytes(pack.SIZE)
        trace = signed(study.REPORT / f"training-{k}.json")["trace"]
        normal, _ = export.restore(weights, json.loads(proof))
        check(
            record
            == dict(
                inputs=list(map(digest, inputs)),
                dictionary=info,
                trace=trace,
                normal=normals(normal),
            ),
            "A replay drift",
        )
        codes = [
            [item["reproduction"][name]["sha"] for name in ("prior", "scene")] for item in trace
        ]
        pack.restore(raw, codes)
        out.append(dict(sha=old.cache(study.OUT / f"tilt-{k}.bin", raw), models=codes))
        print("Sealed tilt", k, flush=True)
    study.commit(FILE, dict(weights=out, files=bindings()), again, signed(menus.RESULT)["stamp"])


def payloads():
    body = signed(FILE)
    check(body["files"] == bindings(), "Compilation drift")
    for k, (meta, base) in enumerate(zip(body["weights"], original.payloads(), strict=True)):
        info, _ = study.get(k)
        raw = (study.OUT / f"tilt-{k}.bin").read_bytes()
        check(digest(raw) == meta["sha"], "Changed child weights")
        cfg = serial(
            dict(hashes=meta["models"], valid=info["valid"], codes=info["representatives"])
        )
        yield (*base, cfg, raw)


if __name__ == "__main__":
    run()
