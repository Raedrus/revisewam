"""Capture identical pre-pickup starts and execute the sealed branches."""
import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import traceback

import torch

from training.guide_reversal.collector import check_start
from training.guide_reversal.prepickup_scene import PrepickupRunner

from .common import GOAL, OUT, PYTHON, ROOT, digest, log, read, record_command, seal, verify, write
from .pickup_policy import DEST, decide, initialize, read_frozen


def one(phase, index):
    import cv2
    manifest = read_frozen()
    job = manifest["scenes"][index]
    ident = job["scene_id"]
    number = (DEST / "logs" / f"{ident}.lock").open("a")
    fcntl.flock(number,fcntl.LOCK_EX | fcntl.LOCK_NB)
    slot = None
    for i in range(2):
        candidate = (OUT / f".isaac-{i}.lock").open("a")
        try:
            fcntl.flock(candidate,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            candidate.close()
        else:
            slot=candidate
            break
    if slot is None:
        raise RuntimeError("Both Isaac slots occupied")
    common = DEST / "starts" / ident
    receipt = common / "receipt.json"
    if phase=="capture" and receipt.exists():
        verify(common,read(receipt))
        return
    if phase=="execute":
        verify(DEST,read(DEST / "decisions.sha256.json"))
        verify(common,read(receipt))
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    app = check_start()
    runner = PrepickupRunner(manifest,job)
    if phase=="capture":
        if common.exists():
            count=len(list(common.parent.glob(f"{ident}-partial-*")))
            common.rename(common.with_name(f"{ident}-partial-{count+1}"))
        runner.start(job,common)
        write(receipt,seal(common,sorted(p.name for p in common.iterdir())))
        return
    for offset in job["order"]:
        tid = job["branches"][str(offset)]
        lineage = DEST / "audit/attempts" / tid
        lineage.mkdir(parents=True,exist_ok=True)
        published = lineage / "receipt.json"
        if published.exists():
            verify(DEST,read(published)["files_sha256"])
            continue
        folders = {key:DEST / name / tid for key,name in
                   (("public","trials"),("audit","audit/trials"),("terminal","scoring"))}
        attempts = sorted(p for p in lineage.iterdir() if p.is_dir())
        previous = attempts[-1] if attempts else None
        for key,folder in folders.items():
            if folder.exists() and previous:
                shutil.move(folder,previous / f"partial-{key}")
            folder.mkdir(parents=True)
        attempt=lineage / f"{len(attempts)+1:03d}"
        attempt.mkdir()
        write(attempt / "start.json",dict(retries=previous.name if previous else None,
                                          scene_id=ident,branch_id=tid,offset=offset,
                                          decisions_sha256=digest(DEST / "decisions.sha256.json")))
        runner.execute(job,offset,folders["public"],folders["audit"],folders["terminal"],common)
        write(folders["public"] / "record.json",dict(trial_id=tid,scene_group=ident,
                                                     grasp_offset_mm=offset,carry_goal_pose=GOAL))
        names=[str(p.relative_to(DEST)) for folder in folders.values() for p in sorted(folder.iterdir())]
        write(published,dict(attempt=attempt.name,files_sha256=seal(DEST,names)))


def launch(phase):
    from concurrent.futures import ThreadPoolExecutor
    manifest=read_frozen()
    extra=dict(PYTHONPATH=str(ROOT),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    if phase=="execute":
        verify(DEST,read(DEST / "decisions.sha256.json"))

    def run(index):
        ident=manifest["scenes"][index]["scene_id"]
        argv=[PYTHON,"-u","-m","training.breakaway_hold_repair_v2.pickup",phase,"--scene",str(index)]
        record_command(OUT,["env",*[f"{k}={v}" for k,v in extra.items()],*argv])
        with (DEST / "logs" / f"{ident}-{phase}.log").open("a") as log:
            subprocess.run(argv,cwd=ROOT,env=os.environ|extra,stdout=log,stderr=subprocess.STDOUT,check=True)

    with ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(run,range(len(manifest["scenes"]))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("capture","decide","execute"))
    parser.add_argument("--scene",type=int)
    args=parser.parse_args()
    if args.scene is not None:
        try:
            one(args.phase,args.scene)
        except BaseException:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    log("pickup")
    torch.set_num_threads(1)
    if args.phase=="decide":
        decide(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    else:
        if args.phase=="capture" and not DEST.exists():
            initialize()
        launch(args.phase)
