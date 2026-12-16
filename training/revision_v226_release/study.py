"""Precommit each trained state before releasing its held-out observation payloads."""

from multiprocessing import Pipe
import json
import os
import subprocess
import sys
import time

from training.revision_v22.contracts import ROOT, check, digest, hashes, load, serial
from training.revision_v226_camera.readout import sign, signed
from .model import ARMS, SEEDS
from .evidence import DIR, PLAN, REPORT, SOURCE, eligibility, receipt, rebuild

LOCK = REPORT / "fit-scope.json"
RESULT = REPORT / "predictions.json"
PIN = "864d4358b88be2fe6921c3c8da7370350cfe560d631b76af3d225d79c3e228fe"


def bindings():
    return hashes(
        [
            PLAN,
            *(DIR / p for p in ("__init__.py", "model.py", "evidence.py", "worker.py", "study.py")),
            *(
                ROOT / "training" / p
                for p in (
                    "revision_v22/events.py",
                    "revision_v22/joint_audit.py",
                    "revision_v2/features.py",
                    "revision_v21/views.py",
                    "revision_v225/sensors.py",
                    "revision_v226_camera/readout.py",
                    "revision_v226_integration/station_replay.py",
                )
            ),
            ROOT / "REVISEWAM_2_2_6_IMPLEMENTATION_PLAN.md",
        ]
    )


def launch():
    a, b = Pipe()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "training.revision_v226_release.worker",
            str(b.fileno()),
        ],
        cwd=ROOT,
        pass_fds=(b.fileno(),),
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        },
    )
    b.close()
    return a, proc


def send(pipe, split, items, *, fit):
    h = bytes(32)
    for i in split:
        x, y = items[i]
        data = x + y.tobytes() if fit else x
        pipe.send_bytes(data)
        h = bytes.fromhex(digest(h + data))
    return h.hex()


def execute(fold, items, k, replay):
    path = REPORT / f"fold-{k}.json"
    link, job = launch()
    try:
        check(link.poll(60) and link.recv_bytes(5) == b"READY", "Blind worker not ready")
        h = send(link, fold["fit"], items, fit=True)
        check(link.poll(90), "Fit timeout")
        body = json.loads(link.recv_bytes(32768))
        check(
            body["fit"] == h
            and len(body["loss"]) == 3
            and all(len(t) == 200 for t in body["loss"]),
            "Fit release",
        )
        record = dict(scope=digest(LOCK), source=digest(SOURCE), fold=k, **body)
        if not replay:
            sign(path, dict(stamp=time.time_ns(), **record))
        locked = signed(path)
        stamp = locked.pop("stamp")
        check(locked == record and stamp > signed(LOCK)["stamp"], "Wrong fit commitment")
        # The held packet has neither target nor metadata. It is withheld until the above lock.
        test = send(link, fold["held"], items, fit=False)
        check(link.poll(60), "Inference timeout")
        prediction = json.loads(link.recv_bytes(1_048_576))
        check(
            prediction["inputs"] == test
            and prediction["state"] == locked["state"]
            and set(prediction["grid"]) == set(ARMS),
            "Held result mismatch",
        )
    finally:
        link.close()
        try:
            code = job.wait(timeout=15)
        except subprocess.TimeoutExpired:
            job.kill()
            job.wait()
            raise
    check(code == 0, "Aborted fit worker")
    print("Replayed" if replay else "Locked", k, body["state"][:16], flush=True)
    return dict(commit=digest(path), **prediction)


def setup(replay):
    rows, folds = eligibility()
    data = rebuild(rows)
    evidence = receipt(rows, folds, data)
    check(digest(serial(evidence)) == PIN, "Unregistered development data")
    cfg = load(PLAN)
    check(
        tuple(cfg["arms"]) == ARMS
        and tuple(cfg["neural"]["seeds"]) == SEEDS
        and cfg["ridge"] == 0.01
        and cfg["permission"]
        == {k: (k == "release_only_development_fits") for k in cfg["permission"]},
        "Study scope changed",
    )
    if not replay:
        check(not any(f.exists() for f in (SOURCE, LOCK, RESULT)), "Fits already registered")
        sign(SOURCE, evidence)
        sign(LOCK, dict(stamp=time.time_ns(), source=digest(SOURCE), files=bindings()))
    check(
        signed(SOURCE) == evidence
        and signed(LOCK)["files"] == bindings()
        and signed(LOCK)["source"] == digest(SOURCE),
        "Stale or changed source",
    )
    return rows, folds, data


def run(replay=False):
    rows, folds, data = setup(replay)
    results = [execute(f, data, i, replay) for i, f in enumerate(folds)]
    check(signed(LOCK)["files"] == bindings(), "Changed fit graph")
    out = dict(scope=digest(LOCK), folds=results)
    if not replay:
        sign(RESULT, dict(stamp=time.time_ns(), **out))
    lock = signed(RESULT)
    check(
        lock.pop("stamp") > max(signed(REPORT / f"fold-{k}.json")["stamp"] for k in range(4))
        and lock == out,
        "Replay or timeline mismatch",
    )
    return rows, folds, data, results


if __name__ == "__main__":
    run()
