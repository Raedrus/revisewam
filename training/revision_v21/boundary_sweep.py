"""Independent fixed-instrument resolution challenge. No learner, policy change or promotion."""
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import subprocess
import os
import random
import time
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ROOT,PickupV2,check,digest,load,publish,serial
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.collect import png
from training.revision_v2.sensors import tip_pose,finger_gap_m
from .contracts import OUT,OLD,HERE,REPORT,once
from .recovery import wait_memory
from .journal import claim,bind,verify_authority,consumed,lease,capacity
from .inspector_collect import anchors
from .executor import isolated,execute
from .contrast_collect import Trace
from .inspector_fit import pixels
from .matched_lock import FREEZE,ARMS,original,a1,isolated as matched,packet
from .reference import BoundaryRead,REFERENCE
from .events import reduce_events
from .instrument import read
from .screen import check_motor

PLAN=ROOT/"plans/revision-v21-boundary.json"
ROLE="boundary_probe"
REGISTER="boundary_allocation"
LEDGER=REPORT/"boundary-assignments.json"
REG=REPORT/(REGISTER+"-authority.json")
AUTH=REPORT/(ROLE+"-authority.json")
PRED=REPORT/"boundary-predictions.json"
SENSOR=REPORT/"boundary-sensor.json"
RESULT=REPORT/"boundary-external.json"
STORE=OUT/"boundary"


def assign(cfg,past,poses):
    rng=random.Random(cfg["seed"])
    rows=[]
    for layout in cfg["layouts"]:
        steps=cfg["steps_um"].copy()
        rng.shuffle(steps)
        check(len(steps)==cfg["groups_per_layout"],"Wrong grid")
        for draw,d in enumerate(steps):
            jitter=[round(rng.uniform(-s,s),4) for s in (2,3,4)]
            check(tuple(jitter) not in past,"Sibling overlap")
            past.add(tuple(jitter))
            g=digest(serial([ROLE,jitter]))[:20]
            a,b=rng.sample(range(len(poses)),2)
            t=rng.uniform(.1,.9)
            anchor=poses[a]*t+poses[b]*(1-t)
            anchor[:7]+=[rng.uniform(-.004,.004) for _ in range(7)]
            anchor[-2:]=rng.uniform(.031,.0395)
            xy=[.340+rng.uniform(-.001,.001),.115+rng.uniform(-.001,.001),.023]
            yaw=rng.uniform(-.9,.9)
            for j,sign in enumerate(rng.sample((-1,1),2)):
                rows.append(dict(role=ROLE,slot=digest(serial([g,j]))[:20],jitter=jitter,group=g,layout=layout,
                     ordinal=j,draw=draw,band_um=d,shim_mm=round(1.5+sign*d*.001,3),arm="P1",goal=[0,13],
                     mode="free",gap=None,native=False,anchor=anchor.tolist(),position=xy,yaw=yaw))
    check(len(rows)==len({r["slot"] for r in rows})==cfg["n"]==64,"Budget")
    return rows


def register():
    cfg=load(PLAN)
    base=verify_authority("inspector_execution",digest(REPORT/"inspector_execution-authority.json"))
    verify_authority("inspector-matched-freeze",digest(FREEZE))
    prev=[REPORT/"place-schedule.json",*(OLD/"cohorts").glob("*/schedule.json"),
          *(REPORT/(n+"-assignments.json") for n in ("review","handoff","qualification","motion",
                                         "contrast","inspector-matched","foreground","height","carry"))]
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for f in prev:
        past.update(tuple(r["jitter"]) for r in load(f)["rows"])
    poses,origins=anchors()
    once(LEDGER,dict(rows=assign(cfg,past,poses),plan=digest(PLAN)))
    files=[PLAN,LEDGER,FREEZE,REFERENCE,*prev,*origins,REPORT/"inspector_execution-authority.json",
           ROOT/"sim/revisewam_v21/seat_probe.py",*(HERE/(k+".py") for k in ("boundary_sweep","inspector_collect",
           "contrast_collect","matched_audit","inspector_teacher","inspector_report","instrument","journal","screen",
           "executor","record","reference","matched_lock","matched_rgb","inspector_rgb","events"))]
    bind(REGISTER,files,dict(bundle=base["bundle"],n=64,confirmation=False))


def folders(ctx):
    return (STORE/"pairs",STORE/"audit_only") if ctx["staged"] else (OUT/"slots",OUT/"audit_only")


def collect(layout,key):
    ctx=verify_authority(ROLE,key)
    verify_authority(REGISTER,digest(REG))
    cfg=load(PLAN)
    root,audit=folders(ctx)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    wait_memory(12000,cfg)
    with lease(cfg),TemporaryDirectory(prefix="rw21-resolution-") as tmp:
        broker=None if ctx["staged"] else isolated(Path(tmp),ctx["bundle"])
        try:
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
            from sim.revisewam_v21.seat_probe import make,staged,prepare
            env=make(layout)
            for r in load(LEDGER)["rows"]:
                if r["layout"]!=layout:
                    continue
                wait_memory(4500,cfg)
                capacity(cfg)
                t=time.monotonic()
                d=root/r["slot"]
                claim(d,r,key)
                if ctx["staged"]:
                    first,last,q=staged(env,r)
                    for phase,images in (("start",first),("settled",last)):
                        for name,rgb in images.items():
                            png(d/(phase+"-"+name+".png"),rgb)
                    publish(d/"encoders.json",q.tolist())
                    publish(d/"seal.json",{p.name:digest(p) for p in d.iterdir()})
                    settled=True
                else:
                    trace=Trace(env,d,prepare(env,r),"actor",native=False)
                    status=execute(trace,PickupV2(*r["goal"]),broker,"P1")
                    trace.finish(status)
                    settled=status=="withdrawn"
                if settled:
                    publish(audit/(r["slot"]+".json"),env.audit_only()|dict(seal=digest(d/"seal.json")))
                print("SEALED",r["slot"],round(time.monotonic()-t,2),flush=True)
        finally:
            if broker is not None:
                broker.close()


def context():
    verify_authority(REGISTER,digest(REG))
    return verify_authority(ROLE,digest(AUTH))


def lock():
    ctx=context()
    root,_=folders(ctx)
    check(not any(p.exists() for p in (PRED,SENSOR,RESULT)),"Late prediction")
    tokens=[]
    for r in load(LEDGER)["rows"]:
        f=root/r["slot"]
        check(consumed(f,r,digest(AUTH)),"Lost start")
        if ctx["staged"] or load(f/"outcome.json")["status"]=="withdrawn":
            tokens.append(dict(id=r["slot"],seal=digest(f/"seal.json")))
    random.Random(211489).shuffle(tokens)
    votes=[]
    separate=BoundaryRead()
    with original() as old,a1() as first,matched() as current:
        for item in tokens:
            rgb=pixels(root/item["id"],item)
            c,p=old(packet(rgb))
            aux=separate(rgb[2],rgb[3])[0]
            votes.append(dict(**item,original=dict(call=c,prob=p),**first(rgb),**current(rgb),independent=aux))
    once(PRED,dict(rows=votes,locked_ns=time.time_ns(),authority=digest(AUTH),freeze=digest(FREEZE)))
    print("Locked decisions",len(votes),flush=True)


def optical():
    ctx=context()
    root,_=folders(ctx)
    p=load(PRED)
    check(p["authority"]==digest(AUTH) and p["freeze"]==digest(FREEZE) and not RESULT.exists(),"Wrong lock")
    by={r["id"]:r for r in p["rows"]}
    rows=[]
    for r in load(LEDGER)["rows"]:
        i=r["slot"]
        f=root/i
        case=dict(slot=i,group=r["group"],layout=r["layout"],band_um=r["band_um"],graded=i in by,
                  seal=digest(f/"seal.json"),credit=dict.fromkeys(ARMS,False))
        if i in by:
            a=by[i]
            check(a["seal"]==case["seal"],"Different frames")
            case.update(calls={k:a[k]["call"] for k in ARMS},independent=a["independent"],
                     predicted={k:a[k].get("range_mm") for k in ("near","top","dense")})
        if ctx["staged"]:
            q=np.asarray(load(f/"encoders.json"),np.float32)
            case.update(status="staged",eligible=True,commands=0)
        else:
            m,info,cmd,crops=read(r,digest(AUTH))
            check(info["actor"]==ctx["bundle"] and info["arm"]=="P1" and not info["engineered_control"]
                   and (info["status"]=="withdrawn")==case["graded"],"Wrong authority")
            log=check_motor(f,m,info,cmd,crops,"P1")
            q=m["q"][-1]
            e=reduce_events(m,info)
            case.update(status=info["status"],commands=len(log),eligible=e.O.value is True and e.W.value is True)
            if i in by:
                for k in ARMS:
                    case["credit"][k]=reduce_events(m,info,case["calls"][k]).Y.value is True
        check(not case["eligible"] or i in by,"No observation")
        rows.append(dict(**case,tip_mm=(tip_pose(q)[0]*1000).tolist(),gap_mm=float(1000*finger_gap_m(q))))
    check(len(by)==len(p["rows"])==sum(r["graded"] for r in rows),"Unpaired cases")
    once(SENSOR,dict(predictions=digest(PRED),rows=rows,closed_ns=time.time_ns()))
    print("Closed evidence",len(rows),flush=True)


def audit():
    from .matched_audit import describe
    from .inspector_teacher import object_measure
    from .inspector_report import compare
    ctx=context()
    _,sink=folders(ctx)
    sensor=load(SENSOR)
    check(sensor["predictions"]==digest(PRED) and sensor["closed_ns"]>load(PRED)["locked_ns"],"Prediction order")
    data=sensor["rows"]
    for r in data:
        if not r["graded"]:
            r.update(physical=False)
            continue
        src=sink/(r["slot"]+".json")
        a=load(src)
        q=np.asarray(a["q"],np.float32)
        check(a["seal"]==r["seal"] and np.allclose(tip_pose(q)[0]*1000,r["tip_mm"],atol=1e-5,rtol=0)
            and abs(1000*finger_gap_m(q)-r["gap_mm"])<1e-5,"Measurement mismatch")
        r.update(**object_measure(a),audit=digest(src))
    bands={}
    for lo,hi in ((0,100),(100,250),(250,475)):
        sub=[r for r in data if lo<r["band_um"]<=hi]
        bands[str(hi)]=describe(sub,ctx["staged"])
    once(RESULT,dict(staged=ctx["staged"],rows=data,summary=describe(data,ctx["staged"]),
         by_band=bands,sensor=digest(SENSOR),scored_ns=time.time_ns(),paired=compare(data,"binary","dense"),
         note="Independent resolution stress only. No training, threshold changes or promotion."))
    print("Closed independent boundary comparison")


def run():
    cfg=load(PLAN)
    base=verify_authority(REGISTER,digest(REG))
    left=datetime.fromisoformat(cfg["deadline"]).timestamp()-time.time()
    prior=REPORT/"carry-predictions.json"
    check(left>=600 and prior.is_file() and not AUTH.exists(),"No repeat or late study")
    key=bind(ROLE,[PLAN,REG,LEDGER,prior,FREEZE,HERE/"boundary_sweep.py"],
             dict(**base,staged=left<1500,remaining_s=left))
    print("Registered",64,"staged" if left<1500 else "executed",flush=True)
    for layout in cfg["layouts"]:
        log=OUT/"logs"/f"{ROLE}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.boundary_sweep",layout,key],
                              stdout=out,stderr=subprocess.STDOUT).returncode
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key))
        check(rc==0,"Interrupted acquisition")
    lock()
    optical()


if __name__=="__main__":
    cv2.setNumThreads(1)
    if len(sys.argv)==2:
        {"register":register,"run":run,"lock":lock,"optical":optical,"audit":audit}[sys.argv[1]]()
    elif len(sys.argv)==3 and sys.argv[1] in ("IO","OI"):
        try:
            collect(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Unexpected operation")
