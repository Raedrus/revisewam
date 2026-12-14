"""Run only the signed finite actor comparison. Future milestones use distinct authorities."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import time
from training.revision_v2.contracts import ROOT, HERE as V2, check, digest, publish
from .contracts import PLAN, DESIGN, OUT, HERE, PARENT, REPORT
from .roles import config, register, schedule, ROLES, SCHEDULE
from .journal import bind, capacity
from .regression import run as regression


def authority(role):
    cfg = config()
    files = [PLAN, DESIGN, SCHEDULE, PARENT/"bundle.json", ROOT/"sim/revisewam_v21/scene.py",
        ROOT/"sim/revisewam_v2/scene.py", ROOT/"sim/scene.py", ROOT/"sim/rack_scene.py",
        ROOT/"sim/workspace_mount.py",ROOT/"sim/wrist_mount.py",ROOT/"sim/cameras.py"]
    files += [V2/(k+".py") for k in ("__init__","executor","isolation","features","contracts","collect",
        "registry","control_data","feedback","handoff","policy","actuator","replay","matching","actors","sensors","rgb")]
    files += [HERE/(k+".py") for k in ("__init__","events","journal","contracts","roles","record","run","regression")]
    extra = dict(role=role,tests=regression())
    if role == ROLES[1]:
        from .fit_actor import verified
        files += [HERE/(k+".py") for k in ("actors","motor_worker","executor","fit_actor","corrections","screen")]
        files += [V2/"visual_judge.py", REPORT/"fit.json", REPORT/"instrument.json"]
        extra["bundle"] = verified()
    return bind(role,files,extra)


def batch(role):
    for k in ("logs","slots","audit_only","receipts"):
        (OUT/k).mkdir(parents=True,exist_ok=True)
    rows = schedule(role)
    capacity(config())
    key = authority(role)
    def launch(layout):
        log = OUT/"logs"/f"{role}-{layout}-{time.time_ns()}.log"
        cmd = [sys.executable,"-B","-u","-m","training.revision_v21.record",role,layout,key]
        print("START",layout,key,log,flush=True)
        with log.open("xb") as f:
            p = subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,env=os.environ|{
                "PYTHONPATH":str(ROOT),"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
        publish(log.with_suffix(".json"),dict(exit=p.returncode,authority=key,layout=layout))
        return p.returncode
    with ThreadPoolExecutor(max_workers=2) as pool:
        exits = list(pool.map(launch,("IO","OI")))
    check(exits == [0,0], "Worker exited, inspect logs")
    check(all((OUT/"slots"/r["slot"]/"seal.json").exists() for r in rows), "Missing attempt")
    print("CLOSED",role,len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile",choices=("inspect","development"))
    parser.add_argument("--role",choices=ROLES)
    args = parser.parse_args()
    if args.profile == "inspect":
        print(len(register()),"registered",regression())
    else:
        check(args.role is not None,"Choose an allocated stage")
        batch(args.role)
