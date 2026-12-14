"""Clean feedback comparison over new staged, precision and live roles.

The reference annotations and adjudication are separate operations. No truth is
read when allocating, collecting, fitting, inferring, or qualifying a sensor.
"""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import random
import subprocess
import sys
import time
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ROOT,PickupV2,check,digest,load,publish,serial
from training.revision_v2.registry import historical,scheduled
from training.revision_v2.collect import png
from .contracts import OLD,OUT,REPORT,HERE,once
from .journal import bind,capacity,lease,claim,verify_authority,consumed
from .opening import runtime
from . import review_acquisition as old
from . import instrument
from .contrast_collect import Trace
from .executor import execute,isolated as motor
from .events import reduce_events
from .recovery import wait_memory
from .inspector_collect import anchors
from .inspector_fit import pixels
from .face_isolation import isolated
from .review_labels import inputs,make_panels,annotate
from .review_fit import metrics
from .screen import check_motor

STAGE="face_stage"
PRECISION="face_resolution"
LIVE="face_live"
ROLES=(STAGE,PRECISION,LIVE)
N={STAGE:48,PRECISION:64,LIVE:64}
PLAN=ROOT/"plans/revision-v21-face.json"
LEDGER=REPORT/"face-assignments.json"
REG=REPORT/"face-allocation-authority.json"
FREEZE=REPORT/"face-freeze-authority.json"
BASE=OUT/"face"
RULE=ROOT/"plans/revision-v21-review.json"


def file(role,kind):
    check(role in ROLES,"Unknown role")
    return REPORT/(role+"-"+kind+".json")


def alloc(seed,known,poses):
    rng=random.Random(seed)
    oldplan=load(RULE)
    # Generate the fixed old balance. Only the challenge portion is assigned.
    jobs=old.build(dict(oldplan,seed=seed+1),known)
    rows=[dict(r,role=STAGE) for r in jobs if r["role"]=="judge_challenge"]
    for role in (PRECISION,LIVE):
        for layout in ("IO","OI"):
            bands=[50,100,250,500]*4
            rng.shuffle(bands)
            for i,band in enumerate(bands):
                jitter=[round(rng.uniform(-s,s),4) for s in (2,3,4)]
                check(tuple(jitter) not in known,"Sibling overlap")
                known.add(tuple(jitter))
                g=digest(serial([role,layout,jitter]))[:20]
                x,y=rng.sample(range(len(poses)),2)
                t=rng.uniform(.1,.9)
                anchor=poses[x]*t+poses[y]*(1.-t)
                anchor[:7]+=[rng.uniform(-.004,.004) for _ in range(7)]
                anchor[-2:]=rng.uniform(.031,.0395)
                center=[.340+rng.uniform(-.001,.001),.115+rng.uniform(-.001,.001),.023]
                yaw=rng.uniform(-.9,.9)
                for j,sign in enumerate(rng.sample((-1,1),2)):
                    r=dict(role=role,group=g,slot=digest(serial([g,j]))[:20],jitter=jitter,
                           layout=layout,ordinal=j,draw=i,mode="free",gap=None,goal=[0,13],arm="P1",native=False)
                    if role==PRECISION:
                        r.update(anchor=anchor.tolist(),position=center,yaw=yaw,
                                 band_um=band,shim_mm=round(1.5+sign*band/1000.,3))
                    elif sign>0:
                        r.update(mode="flat2",gap=16)
                    rows.append(r)
    check(len(set(r["slot"] for r in rows))==len(rows)==sum(N.values()),"Wrong roster")
    return rows


def register():
    cfg=load(PLAN)
    verify_authority("face-freeze",digest(FREEZE))
    check(not cfg["confirmation"] and not LEDGER.exists(),"Already allocated")
    files=[REPORT/"place-schedule.json",*(OLD/"cohorts").glob("*/schedule.json"),*sorted(REPORT.glob("*-assignments.json"))]
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for f in files:
        past.update(tuple(r["jitter"]) for r in load(f)["rows"])
    poses,origins=anchors()
    once(LEDGER,dict(plan=digest(PLAN),rows=alloc(cfg["seed"],past,poses)))
    key=bind("face-allocation",[PLAN,RULE,LEDGER,FREEZE,*files,*origins,HERE/"face_qualification.py",
             REPORT/"reference-check.json",REPORT/"foreground-calibration.json",REPORT/"foreground-fit.json",
             REPORT/"height_probe-authority.json",ROOT/"sim/revisewam_v21/seat_probe.py",
             ROOT/"sim/revisewam_v21/review_scene.py",ROOT/"sim/revisewam_v2/preparation.py",
             *(HERE/(s+".py") for s in ("review_fit","review_acquisition","reference","journal","contrast_collect",
                           "record","instrument","executor","events","screen","opening","audit","inspector_teacher"))],
             dict(counts=N,place=digest(OUT/"actors/bundle.json"),confirmation=False,updates=False))
    print("Disjoint roles registered",key)


def roster(role):
    rows=[r for r in load(LEDGER)["rows"] if r["role"]==role]
    check(len(rows)==N[role],"Roster mismatch")
    return rows


def root(role):
    return BASE/"slots" if role==LIVE else BASE/"pairs"


def check_context(role,key):
    verify_authority("face-freeze",digest(FREEZE))
    verify_authority("face-allocation",digest(REG))
    return verify_authority(role,key)


def worker(role,layout,key):
    ctx=check_context(role,key)
    cfg=runtime()
    wait_memory(11700,cfg)
    with lease(cfg),ExitStack() as stack:
        if role==LIVE:
            d=Path(stack.enter_context(TemporaryDirectory(prefix="rw21-feedback-live-")))
            broker=motor(d,ctx["place"])
            stack.callback(broker.close)
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        if role==STAGE:
            from sim.revisewam_v21.scene import make
        elif role==PRECISION:
            from sim.revisewam_v21.seat_probe import make,staged
        else:
            from sim.revisewam_v2.preparation import make
        env=make(layout)
        for r in roster(role):
            if r["layout"]!=layout:
                continue
            wait_memory(4500,cfg)
            capacity(cfg)
            d=root(role)/r["slot"]
            if role==STAGE:
                with patch.object(old,"REVIEW",BASE):
                    old.stage(env,r,key)
                continue
            t=time.monotonic()
            claim(d,r,key)
            if role==PRECISION:
                before,after,q=staged(env,r)
                for name,packet in (("start",before),("settled",after)):
                    for k,rgb in packet.items():
                        png(d/(name+"-"+k+".png"),rgb)
                publish(d/"encoders.json",q.tolist())
                publish(d/"seal.json",{p.name:digest(p) for p in d.iterdir()})
                available=True
            else:
                trace=Trace(env,d,env.prepare(r),"actor",native=False)
                state=execute(trace,PickupV2(*r["goal"]),broker,"P1")
                trace.finish(state)
                available=state=="withdrawn"
            if available:
                publish(BASE/"audit_only"/(r["slot"]+".json"),env.audit_only()|dict(seal=digest(d/"seal.json")))
            print("CLOSED",r["slot"],round(time.monotonic()-t,2),flush=True)


def assemble(role):
    key=digest(file(role,"authority"))
    ctx=check_context(role,key)
    check(not file(role,"predictions").exists() and not file(role,"external").exists(),"Late prediction")
    tokens=[]
    observed=[]
    for r in roster(role):
        i=r["slot"]
        f=root(role)/i
        check(consumed(f,r,key),"Missing record")
        token=dict(id=i,seal=digest(f/"seal.json"))
        if role==LIVE:
            with patch.object(instrument,"OUT",BASE):
                m,info,cmd,crops=instrument.read(r,key)
            check(info["actor"]==ctx["place"] and info["arm"]=="P1" and not info["engineered_control"],"Wrong policy")
            log=check_motor(f,m,info,cmd,crops,"P1")
            ev=reduce_events(m,info)
            available=info["status"]=="withdrawn"
            healthy=all(getattr(ev,k).value is True for k in "LCAOW")
            observed.append(dict(**token,status=info["status"],eligible=healthy,commands=len(log)))
        else:
            available=True
            observed.append(dict(**token,status="staged",eligible=True,commands=0))
        if available:
            tokens.append(token)
    random.Random(2188681).shuffle(tokens)
    forecasts=[]
    with isolated() as predict:
        for token in tokens:
            f=root(role)/token["id"]
            forecasts.append(dict(**token,**predict(pixels(f,token))))
    once(file(role,"predictions"),dict(authority=key,freeze=digest(FREEZE),attempts=observed,
         rows=forecasts,locked_ns=time.time_ns()))
    if role!=PRECISION:
        make_panels(tokens,BASE/role,lambda t:inputs(t,root(role)/t["id"]))
    print(role,"locked",len(forecasts),len(observed))


def start(role):
    base=verify_authority("face-allocation",digest(REG))
    deps=[REG,LEDGER,FREEZE]
    if role==LIVE:
        stage=file(STAGE,"sensor")
        check(load(stage)["passed"],"Staged feedback insufficient")
        deps.append(stage)
    check(not file(role,"authority").exists(),"No reissue")
    key=bind(role,deps,dict(n=N[role],place=base["place"],no_tuning=True))
    for layout in ("IO","OI"):
        log=OUT/"logs"/f"{role}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.face_qualification",
                  role,layout,key],stdout=out,stderr=subprocess.STDOUT).returncode
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key))
        check(rc==0,"Interrupted collection")
    assemble(role)


def score_sensor(role,votes=None):
    path=file(role,"predictions")
    p=load(path)
    check_context(role,p["authority"])
    check(not file(role,"external").exists() and p["authority"]==digest(file(role,"authority")) and
          p["freeze"]==digest(FREEZE),"Changed enrollment")
    tokens=[dict(id=t["id"],seal=t["seal"]) for t in p["rows"]]
    index={r["id"]:r for r in p["rows"]}
    reference={}
    ref=None
    if role!=PRECISION:
        d=BASE/role
        annotate(tokens,d,votes,lambda t:inputs(t,root(role)/t["id"]))
        ref=digest(d/"consensus.json")
        reference={r["id"]:r for r in load(d/"consensus.json")["rows"]}
    cases=[]
    schedule={r["slot"]:r for r in roster(role)}
    for a in p["attempts"]:
        i=a["id"]
        r=schedule[i]
        t=index.get(i)
        calls={k:t[k] if t else None for k in ("broad","face")}
        blind=reference.get(i)
        if blind:
            check(t["seal"]==blind["seal"]==a["seal"],"Changed blind packet")
        cases.append(dict(**a,group=r["group"],layout=r["layout"],calls=calls,
             reference=blind["consensus"] if blind else None))
    results={}
    if role!=PRECISION:
        cfg=load(RULE)["challenge"]
        for layout in ("IO","OI"):
            a=[r for r in cases if r["eligible"] and r["layout"]==layout]
            results[layout]={"eligible_parents":len({r["group"] for r in a})}
            for k in ("face","broad"):
                results[layout][k]=metrics([r["calls"][k] for r in a],[r["reference"] for r in a],cfg)
    passed=bool(results and all(t["face"]["passed"] and t["eligible_parents"]>=16 for t in results.values()))
    once(file(role,"sensor"),dict(forecasts=digest(path),reference=ref,rows=cases,results=results,
            passed=passed,closed_ns=time.time_ns()))
    print(role,"sensor gate",passed)


def audit(role):
    from .inspector_teacher import object_measure
    from . import audit as external
    src=file(role,"sensor")
    h=digest(src)
    s=load(src)
    p=load(file(role,"predictions"))
    check(s["forecasts"]==digest(file(role,"predictions")) and p["locked_ns"]<s["closed_ns"],"Late sensor result")
    check_context(role,p["authority"])
    graded=[]
    for x in s["rows"]:
        i=x["id"]
        q=BASE/"audit_only"/(i+".json")
        if role==LIVE:
            with patch.object(external,"OUT",BASE):
                g=external.grade(i,x["seal"])
            result=dict(scored=g["scored"],seat=g["object_only"],physical=g["success"],audit=g.get("source"))
        else:
            a=load(q)
            check(a["seal"]==x["seal"],"Detached assessment")
            result=dict(scored=True,audit=digest(q),**object_measure(a))
        graded.append(dict(**x,**result))
    check(h==digest(src),"Changed optical assessment")
    once(file(role,"external"),dict(sensor=h,rows=graded,scored_ns=time.time_ns(),scope="Independent read only"))
    print(role,"independent reading complete")


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if len(sys.argv)==2 and sys.argv[1]=="register":
        register()
    elif len(sys.argv)==4 and sys.argv[1] in ROLES:
        try:
            worker(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    elif len(sys.argv)>=3:
        {"start":start,"lock":assemble,"blind":score_sensor,"audit":audit}[sys.argv[1]](*sys.argv[2:])
    else:
        raise ValueError("Unknown stage")
