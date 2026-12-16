"""A-only CPU worker. The predecessor's process helper is specific to its own package."""

from contextlib import contextmanager
from multiprocessing import Pipe
import os
import subprocess
import sys
from training.revision_v22.contracts import ROOT, check


@contextmanager
def learner():
    host, child = Pipe()
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-u",
            "-m",
            "training.revision_v226_refinement.worker",
            str(child.fileno()),
        ],
        pass_fds=(child.fileno(),),
        cwd=ROOT,
        env=env,
    )
    child.close()
    try:
        check(host.poll(120), "Worker startup timeout")
        yield host
    finally:
        host.close()
        try:
            rc = proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    check(rc == 0, "Isolated A worker failed")
