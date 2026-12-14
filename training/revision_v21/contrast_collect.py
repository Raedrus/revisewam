"""Matched, replicated intent probe. Independent of all fit and choice panels."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import random
import subprocess
import sys
import time
import cv2
import torch
from training.revision_v2.contracts import ROOT,PickupV2,check,digest,load,publish,serial
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.collect import png
from .contracts import HERE,OUT,OLD,REPORT,PARENT,DESIGN,once
from .roles import SCHEDULE,config
from .record import ResetPair,SensorTrace
from .journal import capacity,lease,claim,bind,verify_authority,consumed
from .recovery import wait_memory
from .executor import execute,isolated

ROLE="contrast_probe"
PLAN=ROOT/"plans/revision-v21-contrast.json"
LEDGER=REPORT/"contrast-assignments.json"
BLIND=OUT/"contrast_blind"


def allocate(plan,past):
    rng=random.Random(plan["seed"])
    rows=[]
    for draw in range(plan["draws"]):
        jitter=[round(rng.uniform(-u,u),4) for u in (2,3,4)]
        check(tuple(jitter) not in past,"Repeated parent")
        past.add(tuple(jitter))
        group=digest(serial([ROLE,jitter]))[:20]
        for layout in plan["layouts"]:
            siblings=list(product(plan["setups"],range(plan["repeats"]),plan["menu"]))
            rng.shuffle(siblings)
            for ordinal,((mode,gap),rep,goal) in enumerate(siblings):
                match=digest(serial([group,layout,mode,gap,rep]))[:20]
                slot=digest(serial([match,goal]))[:20]
                rows.append(dict(role=ROLE,slot=slot,match=match,group=group,jitter=jitter,draw=draw,ordinal=ordinal,
                      replicate=rep,layout=layout,arm="P1",goal=goal,mode=mode,gap=gap,native=draw==rep==0))
    check(len(rows)==len({r["slot"] for r in rows})==plan["attempts"]==128,"Wrong study cost")
    return rows


def register():
    cfg=config()
    plan=load(PLAN)
    check(plan["design"]==digest(DESIGN) and plan["role"]==ROLE,"Different proposal")
    prev=[SCHEDULE,REPORT/"handoff-assignments.json",REPORT/"review-assignments.json",
          REPORT/"qualification-assignments.json",REPORT/"motion-assignments.json",
          *(OLD/"cohorts").glob("*/schedule.json")]
    evidence=[]
    for name in ("actor_qualify","controls","live_review_qualify","motion_probe"):
        p=REPORT/(("motion-probe" if name=="motion_probe" else name)+".json")
        info=load(p)
        ctx=verify_authority(name,info["authority"])
        check(ctx["candidate"]=="P1" and ctx["bundle"]==digest(OUT/"actors/bundle.json"),"Actor drift")
        if name in ("actor_qualify","controls"):
            check(info["passed"],"Motor eligibility failed")
        evidence.append(p)
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for p in prev:
        past.update(tuple(r["jitter"]) for r in load(p)["rows"])
    rows=allocate(plan,past)
    once(LEDGER,dict(plan=digest(PLAN),rows=rows))
    src=[PLAN,LEDGER,DESIGN,*prev,*evidence,REPORT/"reference-check.json",OUT/"actors/bundle.json",PARENT/"bundle.json",
         ROOT/"plans/revision-v21-place.json",ROOT/"sim/revisewam_v2/scene.py",ROOT/"sim/revisewam_v2/preparation.py"]
    src.extend(HERE/(k+".py") for k in ("contrast_collect","contrast_analysis","contrast_audit","record",
                "executor","actors","motor_worker","journal","roles","instrument","recovery","events","screen",
                "reference","review_labels","review","contracts"))
    src.extend(ROOT/"training/revision_v2"/(k+".py") for k in ("collect","matching","isolation","feedback",
                "policy","actuator","features","sensors","handoff","contracts","control_data"))
    capacity(cfg)
    return bind(ROLE,src,dict(candidate="P1",bundle=ctx["bundle"],n=len(rows),updates=False,review="blind_reference_only"))


class Trace(SensorTrace):
    def boundary(self,name):
        super().boundary(name)
        if name in ("lift","arrival"):
            png(self.folder/(name+"-comparison.png"),self.comparison)


def trial(env,row,key,worker,cfg):
    f=OUT/"slots"/row["slot"]
    claim(f,row,key)
    started=time.monotonic()
    initial=env.prepare(row)
    sensor=ResetPair(env,f,row["match"],cfg["matching"])
    tr=Trace(sensor,f,initial,"actor",native=row["native"])
    status=execute(tr,PickupV2(*row["goal"]),worker,"P1")
    tr.finish(status)
    if status=="withdrawn":
        publish(OUT/"audit_only"/(row["slot"]+".json"),env.audit_only()|dict(seal=digest(f/"seal.json")))
    print("CLOSED",row["slot"],status,round(time.monotonic()-started,2),flush=True)


def worker(layout,key):
    ctx=verify_authority(ROLE,key)
    cfg=config()
    rows=[r for r in load(LEDGER)["rows"] if r["layout"]==layout]
    todo=[r for r in rows if not consumed(OUT/"slots"/r["slot"],r,key)]
    if not todo:
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    wait_memory(9300,cfg)
    with lease(cfg),TemporaryDirectory(prefix="rw21-contrast-") as tmp:
        broker=isolated(Path(tmp),ctx["bundle"])
        try:
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
            from sim.revisewam_v2.preparation import make
            env=make(layout)
            for row in todo:
                wait_memory(3600,cfg)
                capacity(cfg)
                trial(env,row,key,broker,cfg)
        finally:
            broker.close()


def launch():
    key=register()
    for layout in load(PLAN)["layouts"]:
        path=OUT/"logs"/f"{ROLE}-{layout}-{time.time_ns()}.log"
        with path.open("xb") as out:
            rc=subprocess.run([sys.executable,"-u","-B","-m","training.revision_v21.contrast_collect",layout,key],
                              stdout=out,stderr=subprocess.STDOUT).returncode
        publish(path.with_suffix(".json"),dict(exit=rc,layout=layout,authority=key))
        check(rc==0,"Interrupted headroom study")
    from .contrast_analysis import blind
    blind(key)


if __name__=="__main__":
    if len(sys.argv)==1:
        launch()
    elif len(sys.argv)==3:
        try:
            worker(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Denied")
