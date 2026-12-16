"""Host wrapper. Training and testing always run in different interpreters."""

from contextlib import contextmanager
from multiprocessing import Pipe
import json, os, sys, subprocess
import numpy as np
from training.revision_v2.contracts import ROOT, check, digest
from . import worker, codec, visual as vis


@contextmanager
def process(mode):
    link, sock = Pipe()
    p = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "training.revision_v226_redesign.worker",
            str(sock.fileno()),
            mode,
        ],
        cwd=ROOT,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        pass_fds=(sock.fileno(),),
    )
    sock.close()
    try:
        check(link.poll(90) and link.recv_bytes(5) == b"READY", "No forecaster")
        yield link
    finally:
        if mode == "predict":
            try:
                link.send_bytes(b"")
            except (EOFError, BrokenPipeError, ConnectionResetError):
                pass
        link.close()
        try:
            rc = p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            raise
    check(rc == 0, "Worker failed")


def train(parts):
    with process("fit") as pipe:
        pipe.send_bytes(len(parts[2]).to_bytes(2, "little"))
        for data in parts:
            pipe.send_bytes(data)
        check(pipe.poll(1200), "Training deadline")
        proof = json.loads(pipe.recv_bytes(1024 * 1024))
        weights = pipe.recv_bytes(codec.SIZE)
    check(
        proof["inputs"] == list(map(digest, parts))
        and proof["sha"] == digest(weights)
        and len(weights) == codec.SIZE,
        "Optimizer input drift",
    )
    return proof, weights


@contextmanager
def predictor(weights):
    with process("predict") as pipe:
        pipe.send_bytes(weights)
        check(pipe.recv_bytes(32).hex() == digest(weights), "Changed forecast package")
        yield pipe


def query(pipe, x):
    raw = x.astype("<f4").tobytes()
    pipe.send_bytes(raw)
    answer = pipe.recv_bytes(worker.OUT_SIZE + 32)
    check(answer[:32].hex() == digest(raw), "Different observation")
    v = np.frombuffer(answer[32:], "<f8")
    p, q = np.split(v, [7 * int(np.prod(vis.HISTORY))])
    check(np.isfinite(v).all(), "Nonfinite output")
    return p.reshape(7, *vis.HISTORY), q.reshape(7, *vis.DISCRETE)
