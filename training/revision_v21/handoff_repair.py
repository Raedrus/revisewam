"""Controlled handoff study. No object state, grade, placement action or terminal sensor."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import random
import subprocess
import sys
import time
import numpy as np
import cv2
from training.revision_v2.contracts import check,digest,load,publish,serial,verify,ROOT,PickupV2
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.actuator import dispatch
from training.revision_v2.collect import png,npz
from training.revision_v2.executor import run_policy
from training.revision_v2.isolation import isolated_broker,assemble
from .contracts import HERE,OLD,OUT,PARENT,REPORT,once
from .journal import bind,verify_authority,capacity,lease,claim,consumed
from .recovery import wait_memory
from .handoff_collect import Trace,HandoffRecorded

PLAN=ROOT/"plans/revision-v21-handoff-repair.json"
ROLES=("foreground_cal","foreground_challenge")
STORE=OUT/"foreground"
LEDGER=REPORT/"foreground-assignments.json"
AUTH="foreground-acquisition"
FIT=REPORT/"foreground-fit.json"


def assign(cfg,past):
    rng=random.Random(cfg["seed"])
    rows=[]
    for role in ROLES:
        for j in range(cfg["draws"][role]):
            a=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
            check(tuple(a) not in past,"Handoff overlap")
            past.add(tuple(a))
            group=digest(serial([role,a]))[:20]
            goals=cfg["goals_mm"].copy()
            rng.shuffle(goals)
            for i,goal in enumerate(goals):
                mode=("free","flat2")[(j//2)%2]
                slot=digest(serial([group,goal]))[:20]
                rows.append(dict(slot=slot,group=group,role=role,draw=j,goal=goal,layout=("IO","OI")[j%2],
                     jitter=a,mode=mode,gap=None if mode=="free" else 16,ordinal=i,
                     sign=0 if role==ROLES[0] else (1 if i%2==0 else -1)))
    check(len(rows)==len({r["slot"] for r in rows})==96,"Wrong budget")
    return rows


def register():
    p=load(PLAN)
    check(not p["confirmation"] and p["perturb_rad"]==.05 and p["ramp"]==15 and p["hold"]==9,"Off protocol")
    paths=[REPORT/"place-schedule.json",*(OLD/"cohorts").glob("*/schedule.json"),
           *(REPORT/(n+"-assignments.json") for n in ("review","handoff","qualification","motion","contrast","inspector-matched"))]
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for path in paths:
        past.update(tuple(r["jitter"]) for r in load(path)["rows"])
    rows=assign(p,past)
    once(LEDGER,dict(plan=digest(PLAN),rows=rows))
    files=[PLAN,LEDGER,FIT,REPORT/"handoff-acquisition-authority.json",*paths,
           ROOT/"plans/revision-v21-handoff.json",ROOT/"sim/revisewam_v2/preparation.py",PARENT/"bundle.json"]
    files.extend(HERE/(k+".py") for k in ("handoff","handoff_collect","handoff_fit","handoff_repair",
        "foreground","foreground_study","visibility","hold_reference","stereo","instrument","record","journal"))
    files.extend(ROOT/"training/revision_v2"/(k+".py") for k in ("executor","actuator","isolation","sensors","collect"))
    return bind(AUTH,files,dict(n=96,displacement=True,authority="no PLACE, no simulation labels",
                parent=digest(PARENT/"bundle.json")))


def disturbance(q,original,i,sign,cfg):
    check(sign in (-1,1) and 1<=i<=cfg["ramp"]+cfg["hold"],"Invalid disturbance")
    ref=original.copy()
    ref[0]+=sign*cfg["perturb_rad"]*min(1,i/cfg["ramp"])
    u=dispatch(q,np.r_[ref[:7]-q[:7],ref[7]].astype(np.float32))
    check(np.max(np.abs(u-ref))<1e-5,"Would violate actuator bounds")
    return u


def shift(env,trace,row,cfg):
    original=trace.targets[-1]
    q=[env.read()]
    u=[]
    for i in range(1,cfg["ramp"]+cfg["hold"]+1):
        target=disturbance(q[-1],original,i,row["sign"],cfg)
        u.append(target)
        q.append(env.step(target))
    env.warm(8)
    frames,joints=env.capture()
    check(np.array_equal(joints,q[-1]),"Disturbance exposure drift")
    npz(trace.folder/"shift.npz",q=np.stack(q),u=np.stack(u))
    for k in ("workspace","wrist","comparison"):
        png(trace.folder/("shift-"+k+".png"),frames[k])


def worker(layout,key):
    verify_authority(AUTH,key)
    cfg=load(PLAN)
    todo=[r for r in load(LEDGER)["rows"] if r["layout"]==layout and not consumed(STORE/"slots"/r["slot"],r,key)]
    if not todo:
        return
    cv2.setNumThreads(1)
    import torch
    torch.set_num_threads(1)
    wait_memory(12000,cfg)
    with lease(cfg),TemporaryDirectory(prefix="rw21-foreground-") as tmp:
        d=Path(tmp)
        actor=isolated_broker(d)(assemble(d,PARENT))
        try:
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
            from sim.revisewam_v2.preparation import make
            env=make(layout)
            for r in todo:
                wait_memory(4600,cfg)
                capacity(cfg)
                f=STORE/"slots"/r["slot"]
                claim(f,r,key)
                start=time.monotonic()
                tr=Trace(env,f,env.prepare(r),"actor",native=False)
                try:
                    status=run_policy(tr,PickupV2(*r["goal"]),actor)
                except HandoffRecorded:
                    status="handoff_only"
                    if r["sign"]:
                        shift(env,tr,r,cfg)
                tr.finish(status)
                print("CLOSED",r["slot"],round(time.monotonic()-start,2),flush=True)
        finally:
            actor.close()


def launch():
    key=register()
    for layout in ("IO","OI"):
        log=OUT/"logs"/f"foreground-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.handoff_repair",layout,key],
                              stdout=out,stderr=subprocess.STDOUT).returncode
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key,layout=layout))
        check(rc==0,"Interrupted study")
    rng=random.Random(215238)
    for role in ROLES:
        items=[]
        reached=0
        for r in load(LEDGER)["rows"]:
            if r["role"]!=role:
                continue
            f=STORE/"slots"/r["slot"]
            check(consumed(f,r,key),"Missing charge")
            if load(f/"outcome.json")["status"]!="handoff_only":
                continue
            reached+=1
            for stage in (("arrival","shift") if r["sign"] else ("arrival",)):
                items.append(dict(id=r["slot"],seal=digest(f/"seal.json"),sample=stage))
        rng.shuffle(items)
        once(STORE/(role+".json"),dict(items=items,authority=key,reached=reached,role=role))
        print(role,reached)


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
        raise ValueError("Invalid invocation")
