"""Sensor-only host. Sign executable identity, then predict on every reset, then seal outputs."""

from contextlib import contextmanager
from multiprocessing import Pipe
import json
import subprocess
import sys
import time

from training.revision_v22.contracts import (
    ROOT,
    PANEL,
    check,
    digest,
    hashes,
    load,
    publish,
    serial,
)
from training.revision_v22.controller import pack
from training.revision_v22.registry import authenticate
from training.revision_v226 import provenance as prov
from .protocol import DIR, PLAN, REPORT, REG, LOCK, SIGN, signer
from .sources import authorized, read

EXEC = REPORT / "predictor-lock.json"
RESULT = REPORT / "predictions.json"
KEY = bytes.fromhex(prov.PUBLIC)


def sign(path, body):
    publish(path, dict(body=body, signature=signer().sign(serial(body)).hex()))


def signed(path):
    record = load(path)
    authenticate(KEY, bytes.fromhex(record["signature"]), serial(record["body"]))
    return record["body"]


def identity():
    return hashes(
        [
            DIR / "predictor.py",
            DIR / "readout.py",
            DIR / "sources.py",
            LOCK,
            SIGN,
            REG,
            PLAN,
            ROOT / "sim/workspace_mount.py",
            ROOT / "sim/wrist_mount.py",
            *(
                ROOT / "training" / name
                for name in (
                    "revision_v2/sensors.py",
                    "revision_v2/features.py",
                    "revision_v22/controller.py",
                    "revision_v21/views.py",
                    "revision_v225/sensors.py",
                    "revision_v225/models.py",
                    "revision_v224/worker.py",
                    "revision_v224/model.py",
                    "world_model/models_v21.py",
                    "revision_v226/reset.py",
                    "revision_v226/boundary.py",
                    "revision_v226/prediction.py",
                    "revision_v226_integration/fixture.py",
                    "revision_v226_integration/pooling.py",
                )
            ),
        ]
    )


@contextmanager
def process():
    master, client = Pipe()
    job = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "training.revision_v226_camera.predictor",
            str(client.fileno()),
        ],
        pass_fds=(client.fileno(),),
        cwd=ROOT,
    )
    client.close()
    try:
        check(master.poll(120), "Worker start timed out")
        model = master.recv_bytes(64).decode()

        def exchange(msg):
            master.send_bytes(msg)
            check(master.poll(60), "Predictor timeout")
            return master.recv_bytes(131072)

        yield model, exchange
    finally:
        if job.poll() is None:
            try:
                master.send_bytes(b"")
            except (BrokenPipeError, ConnectionResetError):
                pass
        master.close()
        try:
            rc = job.wait(timeout=30)
        except subprocess.TimeoutExpired:
            job.kill()
            job.wait()
            raise
    check(rc == 0, "Worker aborted")


def infer(rows):
    records = []
    with process() as (model, exchange):
        for slot in sorted(r["slot"] for r in rows):
            check(exchange(b"R") == b"OK", "Reset failure")
            frames = []
            for i in range(3):
                o = read(slot, i)
                value = json.loads(exchange(pack(o)))
                check(value["observation"] == o.key(), "Detached prediction")
                frames.append(value)
            records.append(dict(slot=slot, frames=frames))
            if len(records) % 6 == 0:
                print("Forecasted", len(records), "sealed resets", flush=True)
    return dict(records=records, model=model)


def check_lock(book):
    b = signed(EXEC)
    check(
        b["files"] == identity() and b["head"] == book.head and book.last < b["stamp"],
        "Readout drift",
    )
    check(load(PLAN)["panel_mm"] == [[a.x, a.z] for a in PANEL], "Wrong grasp panel")
    return b


def preflight():
    from handoff.check_v226_integration import validate

    validate()
    rows, book = authorized()
    check(not EXEC.exists() and not RESULT.exists(), "Already locked")
    sign(EXEC, dict(files=identity(), head=book.head, stamp=time.time_ns()))
    return rows, book


def run():
    rows, book = preflight()
    check_lock(book)
    output = infer(rows)
    check_lock(book)
    sign(RESULT, dict(predictor=digest(EXEC), stamp=time.time_ns(), **output))
    print("Predictions sealed", digest(RESULT))


def verified(rows, book, replay=False):
    start = check_lock(book)
    result = signed(RESULT)
    check(
        result["stamp"] > start["stamp"] and result["predictor"] == digest(EXEC), "Prediction seal"
    )
    check(
        [r["slot"] for r in result["records"]] == sorted(r["slot"] for r in rows),
        "Substituted result",
    )
    if replay:
        expected = infer(rows)
        check(
            all(serial(v) == serial(result[k]) for k, v in expected.items()),
            "Sensor replay mismatch",
        )
    return result["records"]


if __name__ == "__main__":
    run()
