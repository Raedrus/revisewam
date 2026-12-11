"""Run only precommitted reset blocks in fresh Isaac processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import subprocess
import sys
import traceback

import cv2
import torch

from training.guide_reversal.collector import RackRunner, begin_attempt, check_start, finish_attempt

from .protocol import OUT, PYTHON, ROOT, STAGES, load_stage, read, record_command, verify


def gate(stage):
    if stage == "locked":
        selection = read(OUT / "models/selection.json")
        if not selection["passed"]:
            raise ValueError("Locked acquisition requires the passed development gate")
        verify(OUT, selection["files_sha256"])
        verify(ROOT, selection["source_sha256"])


def one(stage, ident):
    folder, manifest, sessions = load_stage(stage)
    gate(stage)
    session = next(session for session in sessions if session["session_id"] == ident)
    lock = (folder / "logs" / f"{ident}.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    slot = None
    for index in range(2):
        candidate = (OUT / f".isaac-{index}.lock").open("a")
        try:
            fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            candidate.close()
        else:
            slot = candidate
            break
    if slot is None:
        raise RuntimeError("Both Isaac slots occupied")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    runner = None
    for job in session["jobs"]:
        started = begin_attempt(folder, ident, job, False)
        if started is not None:
            attempt, paths = started
            if runner is None:
                app = check_start()
                runner = RackRunner(manifest)
            record = runner.place_trial(job, ident, paths)
            finish_attempt(folder, ident, job, attempt, paths)
            print(record, flush=True)


def launch(stage):
    folder, _, sessions = load_stage(stage)
    gate(stage)
    verify(ROOT, read(OUT / "precommit.json")["source_sha256"])
    extra = dict(PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                 PYTHONDONTWRITEBYTECODE="1")

    def run(session):
        ident = session["session_id"]
        argv = [PYTHON, "-u", "-m", "training.known_geometry_vq.collect", stage, ident]
        record_command(OUT, ["env", *[f"{k}={v}" for k,v in extra.items()], *argv])
        with (folder / "logs" / f"{ident}.log").open("a") as log:
            subprocess.run(argv, cwd=ROOT, env=os.environ | extra, stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(run, sessions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("session", nargs="?")
    args = parser.parse_args()
    if args.session is None:
        launch(args.stage)
    else:
        try:
            one(args.stage, args.session)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
