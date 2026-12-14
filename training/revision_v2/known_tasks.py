"""Offline registered archive and interventions under the free-pickup-only judge.

The support review route is ineligible. The K0 manifest was registered before
the blind validation. Only the rack-free pickup archive has support changes.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import time
import traceback
import subprocess
import cv2
import torch
from .cohorts import Register,path,locked,source_files,pin_source
from .contracts import HERE,ROOT,OUT,REPORT,check,publish,digest,load,serial
from .effects import ARCHIVE,DEVELOP,add_archive_rows,add_interventions,approved,identifiable,bind
from .domains import require_scope
from .registry import preflight
from .collect import active,lease
from .supplement import record


def register(name):
    check(name in ("archive","interventions"),"Program")
    actor=approved()
    cfg=load(ARCHIVE)
    bank=Register(name,cfg["seed"]+int(name=="interventions"))
    n=(add_archive_rows if name=="archive" else add_interventions)(bank,cfg)
    metadata=dict(actor=actor["bundle"],model=actor["name"],k0=identifiable(actor["bundle"]))
    require_scope(name,dict(description=metadata,rows=bank.rows))
    parts=[HERE/k for k in ("known_tasks.py","domains.py","effects.py","matching.py","skill_controls.py")]
    parts.extend([ROOT/"sim/revisewam_v2/preparation.py",OUT/"actors"/actor["name"]/"bundle.json",
        OUT/"actor_selection.json",REPORT/"actor-qualified.json",REPORT/"probe-exit.json",
        REPORT/"judge-transfer.json",REPORT/"judge.json",ARCHIVE,DEVELOP])
    return bank.seal(metadata,source_files(parts),n)


def worker(name,job):
    cfg=preflight()
    data=locked(name)
    require_scope(name,data)
    todo=[r for r in data["rows"] if r["job"]==job]
    check(todo and len({r["layout"] for r in todo})==1,"Invalid job")
    code=digest(serial(data["inputs"]))
    check(digest(OUT/"sources"/(code+".json"))==code,"Missing code seal")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    kind,driver,cleanup=bind(data,todo)
    with lease(cfg["workers"]):
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        if todo[0]["layout"]=="tray":
            from sim.revisewam_v2.preparation import make
            env=make("tray")
        else:
            # Reuse the exact old-task setup. No new preparation solids or camera settings.
            from sim.revisewam_v2.scene import make
            env=make(todo[0]["layout"])
            env.prepare=lambda row:env.reset(row["jitter"])
        for r in todo:
            active(cfg)
            f=OUT/"slots"/r["slot"]
            if f.exists():
                check((f/"seal.json").exists(),"Interrupted record")
                continue
            record(name,env,r,kind,driver(r),code,native=r.get("native",False))
    cleanup()


def launch(name):
    cfg=preflight()
    active(cfg)
    if not path(name).exists():
        register(name)
    data=locked(name)
    require_scope(name,data)
    pin_source(data)
    jobs={}
    for r in data["rows"]:
        f=OUT/"slots"/r["slot"]
        if f.exists():
            check((f/"seal.json").is_file(),"Interrupted action")
        else:
            jobs.setdefault(r["job"],[]).append(r["slot"])
    if name=="archive":
        import shutil
        check(shutil.disk_usage(OUT).free>=cfg["reserve_bytes"]+sum(map(len,jobs.values()))*205000000,
              "Insufficient capacity for native RGB")
    def do(job):
        file=OUT/"logs"/f"{name}-{job}-{time.time_ns()}.log"
        with file.open("xb") as f:
            r=subprocess.run([sys.executable,"-u","-B","-m","training.revision_v2.known_tasks",name,job],
                              stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
        publish(file.with_suffix(".json"),dict(exit=r.returncode,slots=jobs[job]))
        check(r.returncode==0,"Inspect "+str(file))
        print(job,len(jobs[job]),flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for prefix in ("A","B","intervene"):
            list(pool.map(do,[j for j in jobs if j.startswith(prefix)]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=("archive","interventions"))
    p.add_argument("job",nargs="?")
    args=p.parse_args()
    if args.job:
        try:
            worker(args.name,args.job)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    launch(args.name)
