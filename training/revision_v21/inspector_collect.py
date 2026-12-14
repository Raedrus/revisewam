"""Disjoint extended inspector protocol. Staged setups and actual motor attempts never share a role."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import random
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ROOT,PickupV2,check,digest,load,publish,serial,verify
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.collect import png
from .contracts import HERE,OUT,REPORT,OLD,PARENT,once
from .events import reduce_events
from .journal import bind,capacity,claim,consumed,lease,verify_authority
from .recovery import wait_memory
from .contrast_collect import Trace
from .executor import execute,isolated

PLAN=ROOT/"plans/revision-v21-inspector-matched.json"
LEDGER=REPORT/"inspector-matched-assignments.json"
STORE=OUT/"inspector/matched"
ROLES=("inspector_fit","inspector_challenge","inspector_execution")
ALLOC="inspector-matched"
FREEZE=REPORT/"inspector-matched-freeze-authority.json"
PRIMARY=REPORT/"inspector-freeze-authority.json"


def anchors():
    poses=[]
    sources=[]
    for r in load(REPORT/"place-schedule.json")["rows"]:
        if r["role"]!="actor_rollin_fit":
            continue
        f=OUT/"slots"/r["slot"]
        if not (f/"seal.json").exists():
            continue
        rec=load(f/"seal.json")
        verify(f,{k:rec[k] for k in ("motion.npz","outcome.json","started.json")})
        check(load(f/"started.json")["role"]==r["role"],"Not a motor fit")
        with np.load(f/"motion.npz",allow_pickle=False) as m:
            events=reduce_events(m,load(f/"outcome.json"))
            if events.O.value and events.W.value:
                poses.append(m["targets"][-1].astype(float))
                sources.append(f/"seal.json")
    check(len(poses)==7,"Unexpected withdrawal support")
    return np.stack(poses),sources


def allocate(cfg,past,poses):
    rng=random.Random(cfg["seed"])
    rows=[]
    # Use only the range of training arm targets. Never replay an evaluation arm trajectory.
    for role in ROLES:
        settings=cfg["roles"][role]
        for layout in cfg["layouts"]:
            for draw in range(settings["groups_per_layout"]):
                jitter=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
                check(tuple(jitter) not in past,"Overlap")
                past.add(tuple(jitter))
                group=digest(serial([role,layout,jitter]))[:20]
                a,b=rng.sample(range(len(poses)),2)
                t=rng.uniform(.1,.9)
                anchor=(poses[a]*t+poses[b]*(1-t))
                anchor[:7]+=np.array([rng.uniform(-.004,.004) for _ in range(7)])
                anchor[-2:]=rng.uniform(.031,.0395)
                position=[.340+rng.uniform(-.001,.001),.115+rng.uniform(-.001,.001),.023]
                yaw=rng.uniform(-.9,.9)
                order=list(settings["heights_mm"])
                rng.shuffle(order)
                for j,h in enumerate(order):
                    row=dict(role=role,layout=layout,draw=draw,ordinal=j,group=group,jitter=jitter,shim_mm=h,
                             slot=digest(serial([group,j]))[:20])
                    if role==ROLES[-1]:
                        row.update(goal=[0,13],arm="P1",native=draw==0,mode="free",gap=None)
                    else:
                        row.update(anchor=anchor.tolist(),position=position,yaw=yaw)
                    rows.append(row)
        check(sum(r["role"]==role for r in rows)==settings["n"],"Budget error")
    check(len(rows)==len({r["slot"] for r in rows})==448,"Collision")
    return rows


def register():
    cfg=load(PLAN)
    check(not cfg["confirmation"] and cfg["layouts"]==["IO","OI"],"Wrong scope")
    parent=verify_authority("contrast_probe",digest(REPORT/"contrast_probe-authority.json"))
    verify_authority("inspector-freeze",digest(PRIMARY))
    paths=[*(OLD/"cohorts").glob("*/schedule.json"),REPORT/"place-schedule.json",
           *(REPORT/(k+"-assignments.json") for k in ("review","handoff","qualification","motion","contrast"))]
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for p in paths:
        past.update(tuple(r["jitter"]) for r in load(p)["rows"])
    poses,sources=anchors()
    rows=allocate(cfg,past,poses)
    once(LEDGER,dict(plan=digest(PLAN),rows=rows))
    files=[PLAN,LEDGER,PRIMARY,REPORT/"inspector-plan-authority.json",REPORT/"contrast_probe-authority.json",
        *paths,*sources,OUT/"actors/bundle.json",PARENT/"bundle.json",ROOT/"sim/revisewam_v21/seat_probe.py",
        ROOT/"sim/revisewam_v21/review_scene.py",ROOT/"sim/revisewam_v2/preparation.py",
        ROOT/"sim/revisewam_v2/scene.py",ROOT/"training/fixture_seat_evaluation/terminal.py",
        *(HERE/(k+".py") for k in ("inspector_collect","contrast_collect","record","actors","events","journal",
          "instrument","recovery","screen","executor","motor_worker","inspector_lock","inspector_report"))]
    return bind(ALLOC,files,dict(total=448,bundle=parent["bundle"],independent=True,
                 stage_fit=192,stage_challenge=128,executed=128,confirmation=False))


def folder(r):
    return ((OUT/"slots") if r["role"]==ROLES[-1] else (STORE/"pairs"))/r["slot"]


def scene(env,r,key):
    from sim.revisewam_v21.seat_probe import staged
    d=folder(r)
    claim(d,r,key)
    first,last,q=staged(env,r)
    for phase,images in (("start",first),("settled",last)):
        for name,rgb in images.items():
            check(rgb.shape==(960,1280,3) and rgb.std()>5,"Invalid camera")
            png(d/(phase+"-"+name+".png"),rgb)
    publish(d/"encoders.json",q.tolist())
    publish(d/"seal.json",{p.name:digest(p) for p in d.iterdir()})
    publish(STORE/"audit_only"/(r["slot"]+".json"),env.audit_only()|dict(seal=digest(d/"seal.json")))


def execute_trial(env,r,key,worker):
    from sim.revisewam_v21.seat_probe import prepare
    d=folder(r)
    claim(d,r,key)
    initial=prepare(env,r)
    tr=Trace(env,d,initial,"actor",native=r["native"])
    status=execute(tr,PickupV2(*r["goal"]),worker,"P1")
    tr.finish(status)
    if status=="withdrawn":
        publish(OUT/"audit_only"/(r["slot"]+".json"),env.audit_only()|dict(seal=digest(d/"seal.json")))


def worker(role,layout,key):
    ctx=verify_authority(role,key)
    cfg=load(PLAN)
    items=[r for r in load(LEDGER)["rows"] if r["layout"]==layout and r["role"]==role]
    check(len(items)*2==ctx["n"] and layout in cfg["layouts"],"Scope drift")
    todo=[r for r in items if not consumed(folder(r),r,key)]
    if not todo:
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    wait_memory(12000,cfg)
    with lease(cfg),TemporaryDirectory(prefix="rw21-a2-") as tmp:
        broker=isolated(Path(tmp),ctx["bundle"]) if role==ROLES[-1] else None
        try:
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
            from sim.revisewam_v21.seat_probe import make
            env=make(layout)
            for r in todo:
                wait_memory(4900,cfg)
                capacity(cfg)
                t=time.monotonic()
                if broker is None:
                    scene(env,r,key)
                else:
                    execute_trial(env,r,key,broker)
                print("SEALED",r["slot"],round(time.monotonic()-t,2),flush=True)
        finally:
            if broker is not None:
                broker.close()


def launch(role):
    check(role in ROLES,"Invalid role")
    cfg=load(PLAN)
    allocation=REPORT/(ALLOC+"-authority.json")
    ledger=verify_authority(ALLOC,digest(allocation))
    files=[allocation,PLAN,LEDGER,HERE/"inspector_collect.py"]
    if role!=ROLES[0]:
        verify_authority("inspector-matched-freeze",digest(FREEZE))
        files.append(FREEZE)
    if role==ROLES[-1]:
        files.append(REPORT/"inspector_challenge-predictions.json")
    key=bind(role,files,dict(bundle=ledger["bundle"],role=role,n=cfg["roles"][role]["n"]))
    for layout in cfg["layouts"]:
        log=OUT/"logs"/f"{role}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=subprocess.run([sys.executable,"-u","-B","-m","training.revision_v21.inspector_collect",
                role,layout,key],stdout=out,stderr=subprocess.STDOUT).returncode
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key,layout=layout))
        check(rc==0,"Interrupted acquisition")
    items=[]
    for r in load(LEDGER)["rows"]:
        if r["role"]==role:
            d=folder(r)
            check(consumed(d,r,key),"Missing trial")
            if role!=ROLES[-1] or load(d/"outcome.json")["status"]=="withdrawn":
                items.append(dict(id=r["slot"],seal=digest(d/"seal.json")))
    random.Random(71432).shuffle(items)
    once(STORE/(role+".json"),dict(items=items,authority=key))
    print("Closed",role,len(items))


if __name__=="__main__":
    if len(sys.argv)==2:
        if sys.argv[1]=="register":
            print(register())
        else:
            launch(sys.argv[1])
    elif len(sys.argv)==4 and sys.argv[1] in ROLES:
        try:
            worker(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Invalid operation")
