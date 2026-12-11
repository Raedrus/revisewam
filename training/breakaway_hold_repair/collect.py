"""Acquire precommitted prepared-hold trials in fresh Isaac workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import os
import subprocess
import sys
import traceback

import cv2
import torch

from training.guide_reversal.collector import RackRunner, begin_attempt, check_start, finish_attempt

from .common import OUT, PYTHON, ROOT, read, record_command, verify
from .protocol import STAGES, load_stage

ENV=dict(PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")


@contextmanager
def isaac_slot():
    for i in range(2):
        with (OUT/f".isaac-{i}.lock").open("a") as stream:
            try:
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield
            return
    raise RuntimeError("Both Isaac worker slots are occupied")


def one(stage,ident):
    folder,manifest,sessions=load_stage(stage)
    jobs=next(row["jobs"] for row in sessions if row["session_id"]==ident)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with isaac_slot(), (folder/"logs"/f"{ident}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runner=None
        for job in jobs:
            started=begin_attempt(folder,ident,job,False)
            if started is None:
                continue
            attempt,paths=started
            if runner is None:
                app=check_start()
                runner=RackRunner(manifest)
            row=runner.place_trial(job,ident,paths)
            finish_attempt(folder,ident,job,attempt,paths)
            print(row,flush=True)


def launch(stage):
    folder,_,sessions=load_stage(stage)
    anchor="smoke/freeze.json" if stage=="smoke" else "precommit.json"
    verify(ROOT,read(OUT/anchor)["sources"])
    if stage=="dev_5hold":
        read(OUT/"results/extra_train.json")
    def worker(session):
        ident=session["session_id"]
        args=[PYTHON,"-u","-m","training.breakaway_hold_repair.collect",stage,ident]
        record_command(OUT,["env",*[f"{k}={v}" for k,v in ENV.items()],*args])
        with (folder/"logs"/f"{ident}.log").open("a") as stream:
            subprocess.run(args,cwd=ROOT,env=os.environ|ENV,stdout=stream,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=min(len(sessions),2)) as pool:
        list(pool.map(worker,sessions))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=STAGES)
    parser.add_argument("session",nargs="?")
    args=parser.parse_args()
    if args.session is None:
        launch(args.stage)
    else:
        try:
            one(args.stage,args.session)
        except BaseException:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
