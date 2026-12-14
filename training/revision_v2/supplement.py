"""Budgeted jobs outside acquisition. Every issued slot remains spent across restart."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import os
import sys
import subprocess
import time
import traceback
import cv2
from .contracts import OUT,ROOT,check,digest,load,publish,serial,PickupV2
from .registry import preflight,MANIFEST
from .cohorts import locked,path,pin_source
from .collect import Trace,active,lease


def record(name,env,r,kind,operation,code,native=False):
    slot=r["slot"]
    folder=OUT/"slots"/slot
    folder.mkdir(exist_ok=False)
    publish(folder/"started.json",dict(slot=slot,registry=digest(MANIFEST),source=kind,code=code,
        cohort=digest(path(name)),row=digest(serial(r)),started=time.time_ns()))
    tic=time.monotonic()
    initial=env.reset(r["jitter"]) if "mode" not in r else env.prepare(r)
    if r.get("match"):
        from .matching import Matched
        env=Matched(env,folder,r["match"])
    trace=Trace(env,folder,initial,kind,native=native)
    result=operation(trace,PickupV2(*r["goal"]))
    trace.finish(result)
    if result=="withdrawn":
        publish(OUT/"audit_only"/(slot+".json"),env.audit_only()|dict(seal=digest(folder/"seal.json")))
    print("CLOSED",slot,result,len(trace.targets),round(time.monotonic()-tic,2),flush=True)


def work(name,job):
    config=preflight()
    data=locked(name)
    code=digest(serial(data["inputs"]))
    check(digest(OUT/"sources"/(code+".json"))==code,"Missing source seal")
    todo=[r for r in data["rows"] if r["job"]==job]
    check(todo and len(set(r["layout"] for r in todo))==1,"Invalid job")
    layout=todo[0]["layout"]
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    if name=="skill_controls":
        from .skill_controls import bind,require_screen
        require_screen()
    elif name in ("probes","archive","interventions","judge_transfer"):
        from .effects import bind,check_ready
        check_ready(name,data)
    else:
        raise ValueError("Not an active profile")
    kind,step,cleanup=bind(data,todo)
    with lease(config["workers"]):
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        if "mode" in todo[0]:
            from sim.revisewam_v2.preparation import make
        else:
            from sim.revisewam_v2.scene import make
        env=make(layout)
        for r in todo:
            active(config)
            folder=OUT/"slots"/r["slot"]
            if folder.exists():
                check((folder/"seal.json").exists(),"Interrupted. No retry permitted.")
                continue
            record(name,env,r,kind,step(r),code,native=r.get("native",False))
    if cleanup:
        cleanup()


def launch(name):
    cfg=preflight()
    active(cfg)
    data=locked(name)
    pin_source(data)
    jobs={}
    for r in data["rows"]:
        folder=OUT/"slots"/r["slot"]
        if folder.exists():
            check((folder/"seal.json").is_file(),"Interrupted slot requires closure")
        else:
            jobs.setdefault(r["job"],[]).append(r["slot"])
    def execute(k):
        active(cfg)
        log=OUT/"logs"/f"{name}-{k}-{time.time_ns()}.log"
        with log.open("xb") as f:
            result=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v2.supplement",name,k],
                cwd=ROOT,env=os.environ|{"PYTHONPATH":str(ROOT),"OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
                "OPENBLAS_NUM_THREADS":"1"},stdout=f,stderr=subprocess.STDOUT)
        publish(log.with_suffix(".json"),dict(exit=result.returncode,slots=jobs[k]))
        check(result.returncode==0,f"Inspect {log}")
        print("Finished",k,flush=True)
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        # Dispatch in bounded waves so a broken prerequisite stops the next wave.
        order=list(jobs)
        for i in range(0,len(order),cfg["workers"]):
            list(pool.map(execute,order[i:i+cfg["workers"]]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cohort")
    parser.add_argument("job")
    args=parser.parse_args()
    try:
        work(args.cohort,args.job)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
