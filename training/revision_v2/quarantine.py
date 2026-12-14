"""Recover only never-started assignments following a terminated intervention process."""
import argparse
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
import subprocess
import cv2
import numpy as np
import torch
from .contracts import OUT,REPORT,ROOT,HERE,digest,check,load,serial,verify,publish
from .registry import preflight
from .cohorts import locked,receipt,audit_registration,path
from .domains import require_scope
from .effects import bind
from .collect import active,lease
from .supplement import record

NAME="interventions"
INCIDENT=REPORT/"interruption.json"
INTERRUPTED={"43fb519ca7cbde753602","c1137136d2b8073760d4"}
REMAINING={"338b3aa7009b4c4acce7","9f47b08d90c93d6ec890","55c4ffae4dab63c24ebf","ac6c9ccaced010d5d372"}


def classify(row):
    f=OUT/"slots"/row["slot"]
    if not f.exists():
        return "untouched"
    if (f/"seal.json").exists():
        return "sealed"
    return "interrupted"


def inspect(row):
    check(row["slot"] in INTERRUPTED and classify(row)=="interrupted","Unexpected fault")
    folder=audit_registration(NAME,row)
    files={p.name:digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
    raw=np.fromfile(folder/"issued.bin",dtype=[("stage","i1"),("target","<f4",9)])
    check(len(raw)>0 and np.all(raw["stage"]==0) and row["stage"]==1 and
          (folder/"issued.bin").stat().st_size==len(raw)*37 and
          (folder/"policy.bin").stat().st_size==len(raw)*648,"Interruption differs from reported prefix")
    return dict(slot=row["slot"],issued_grasp=len(raw),files=files,
            last_write=max(p.stat().st_mtime_ns for p in folder.iterdir()),
            status="interrupted_before_carry",charged=True,available_effect=False)


def seal():
    data=locked(NAME)
    require_scope(NAME,data)
    groups={s:[r for r in data["rows"] if classify(r)==s] for s in ("sealed","untouched","interrupted")}
    check(len(groups["sealed"])==48 and {x["slot"] for x in groups["untouched"]}==REMAINING and
         {x["slot"] for x in groups["interrupted"]}==INTERRUPTED,"Recovery scope mismatch")
    rec=dict(cohort=digest(path(NAME)),supervisor_exit=143,recorded_ns=time.time_ns(),
          program=digest(HERE/"quarantine.py"),sealed=[x["slot"] for x in groups["sealed"]],
          remaining=sorted(REMAINING),quarantined=[inspect(x) for x in groups["interrupted"]],
          disposition="No repeat. Preserve partial bytes, count charged attempts, exclude missing transitions.")
    publish(INCIDENT,rec)
    print("Reserved",len(rec["remaining"]),"Quarantined",len(rec["quarantined"]),flush=True)


def checked():
    data=locked(NAME)
    rec=load(INCIDENT)
    check(rec["cohort"]==digest(path(NAME)) and rec["program"]==digest(HERE/"quarantine.py") and
          set(rec["remaining"])==REMAINING,"Incident ledger changed")
    require_scope(NAME,data)
    check(rec["quarantined"]==[inspect(r) for r in data["rows"] if r["slot"] in INTERRUPTED],
          "Quarantined payload changed")
    for r in data["rows"]:
        if r["slot"] not in REMAINING|INTERRUPTED:
            check(classify(r)=="sealed","Changed original records")
    return data


def worker(job):
    cfg=preflight()
    data=checked()
    todo=[r for r in data["rows"] if r["job"]==job and r["slot"] in REMAINING and classify(r)=="untouched"]
    check(todo and len({r["layout"] for r in todo})==1,"No authorized untouched records")
    code=digest(serial(data["inputs"]))
    check(digest(OUT/"sources"/(code+".json"))==code,"Unpinned inputs")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    kind,driver,cleanup=bind(data,todo)
    with lease(cfg["workers"]):
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        from sim.revisewam_v2.scene import make
        env=make(todo[0]["layout"])
        env.prepare=lambda row:env.reset(row["jitter"])
        for r in todo:
            active(cfg)
            check(classify(r)=="untouched","Replay prohibited")
            record(NAME,env,r,kind,driver(r),code,native=False)
    cleanup()


def run():
    if not INCIDENT.exists():
        seal()
    data=checked()
    def execute(job):
        file=OUT/"logs"/f"recover-{job}-{time.time_ns()}.log"
        with file.open("xb") as out:
            proc=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v2.quarantine",job],
                               stdout=out,stderr=subprocess.STDOUT,cwd=ROOT)
        check(proc.returncode==0,"Inspect "+str(file))
        print("Closed",job,flush=True)
    jobs={r["job"] for r in data["rows"] if r["slot"] in REMAINING and classify(r)=="untouched"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(execute,sorted(jobs)))
    data=checked()
    check(sum(classify(r)=="sealed" for r in data["rows"])==52,"Interrupted recovery")
    receipt(REPORT/"recovery.json",dict(incident=digest(INCIDENT),registry=digest(path(NAME)),
          recovered={s:digest(OUT/"slots"/s/"seal.json") for s in sorted(REMAINING)},sealed=52,charged=54))


if __name__=="__main__":
    if len(sys.argv)==1:
        run()
    else:
        try:
            worker(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
