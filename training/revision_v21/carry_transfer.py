"""Paired evaluation of the sealed CARRY calibration at a gap absent in practice."""
from contextlib import ExitStack
from datetime import datetime
import os
import random
import subprocess
import sys
import time
from statistics import mean
import cv2
import torch
from training.revision_v2.contracts import ROOT, check, digest, load, publish, serial
from training.revision_v2.registry import historical, scheduled
from .contracts import HERE, OUT, REPORT, OLD, once
from .carry_fit import FIT, LOCK, TEST, observe
from .carry_probe import create_actor, one
from .carry_score import validate, motor_check
from .contrast_analysis import measure
from .journal import verify_authority, bind, consumed, lease, capacity
from .recovery import wait_memory
from .roles import config
from .matched_lock import FREEZE, ARMS, original, a1, isolated as matched, packet
from .inspector_fit import pixels
from .reference import BoundaryRead, REFERENCE
from .projection_probe import compare

ROLE="carry_transfer"
PLAN=ROOT/"plans/revision-v21-carry-transfer.json"
SCHEDULE=REPORT/"transfer-assignments.json"
REG=REPORT/"transfer-plan-authority.json"
AUTH=REPORT/(ROLE+"-authority.json")
PRED=REPORT/"transfer-predictions.json"
SENSOR=REPORT/"transfer-sensor.json"
RESULT=REPORT/"transfer-external.json"
VARIANTS=("parent","conditioned")


def schedule(seed,past):
    rng=random.Random(seed)
    rows=[]
    for draw in range(6):
        jitter=[round(rng.uniform(-s,s),4) for s in (2,3,4)]
        check(tuple(jitter) not in past,"Already assigned")
        past.add(tuple(jitter))
        group=digest(serial([ROLE,jitter]))[:20]
        for layout in ("IO","OI"):
            pair=digest(serial([group,layout,ROLE]))[:20]
            for i,v in enumerate(rng.sample(VARIANTS,2)):
                rows.append(dict(group=group,role=ROLE,slot=digest(serial([pair,v]))[:20],match=pair,layout=layout,
                    mode="flat2",gap=4,goal=[0,13],draw=draw,ordinal=i,variant=v,arm="P1",replicate=0,
                    native=False,jitter=jitter))
    check(len({r["slot"] for r in rows})==24,"Missing pair")
    return rows


def register():
    check(not (REPORT/"carry-predictions.json").exists(),"Motor panel already locked")
    cfg=load(PLAN)
    ctx,model,_,_=validate()
    proof=REPORT/"carry-reproduction.json"
    check(load(proof)["fit"]==digest(FIT) and ctx["bundles"]==model["bundles"],"Unverified motor")
    prev=[REPORT/"place-schedule.json",*(OLD/"cohorts").glob("*/schedule.json"),*sorted(REPORT.glob("*-assignments.json"))]
    past=historical()|{tuple(r["jitter"]) for r in scheduled()}
    for f in prev:
        past.update(tuple(r["jitter"]) for r in load(f)["rows"])
    once(SCHEDULE,dict(rows=schedule(cfg["seed"],past),plan=digest(PLAN)))
    bind("transfer-plan",[PLAN,SCHEDULE,LOCK,FIT,proof,REFERENCE,FREEZE,*prev,
          *(HERE/(k+".py") for k in ("carry_transfer","carry_score","carry_probe","carry_fit","contrast_analysis",
              "journal","recovery","instrument","audit","reference","matched_lock","projection_probe"))],
          dict(n=24,confirmation=False,created_ns=time.time_ns(),place=ctx["place"],bundles=ctx["bundles"]))


def context():
    verify_authority("transfer-plan",digest(REG))
    verify_authority(TEST,digest(LOCK))
    verify_authority("inspector-matched-freeze",digest(FREEZE))
    return verify_authority(ROLE,digest(AUTH))


def worker(layout,key):
    ctx=context()
    cfg=dict(load(PLAN),matching=config()["matching"])
    fit=load(FIT)
    rows=[r for r in load(SCHEDULE)["rows"] if r["layout"]==layout]
    check(len(rows)==12 and digest(AUTH)==key,"Wrong roster")
    wait_memory(11500,cfg)
    with lease(cfg),ExitStack() as stack:
        brokers={v:create_actor(stack,v,ctx) for v in VARIANTS}
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for r in rows:
            wait_memory(4600,cfg)
            capacity(cfg)
            one(env,r,key,brokers[r["variant"]],cfg,fit)


def lock():
    context()
    check(not any(f.exists() for f in (SENSOR,RESULT,PRED)),"Late call")
    reader=BoundaryRead()
    rows=[]
    with original() as old,a1() as first,matched() as a2:
        for r in sorted(load(SCHEDULE)["rows"],key=lambda r:r["slot"]):
            f=OUT/"slots"/r["slot"]
            check(consumed(f,r,digest(AUTH)),"Missing trial")
            t=dict(id=r["slot"],seal=digest(f/"seal.json"))
            votes={}
            ref=None
            if load(f/"outcome.json")["status"]=="withdrawn":
                rgb=pixels(f,t)
                c,p=old(packet(rgb))
                votes=dict(original=dict(call=c,prob=p),**first(rgb),**a2(rgb))
                ref=reader(rgb[2],rgb[3])[0]
                check(set(votes)==set(ARMS) and ref in ("s","m","u"),"Incomplete calls")
            rows.append(dict(**t,calls=votes,independent=ref))
    once(PRED,dict(rows=rows,authority=digest(AUTH),freeze=digest(FREEZE),locked_ns=time.time_ns()))


def summary(rows,key):
    by={}
    for r in rows:
        by.setdefault(r["match"],{})[r["variant"]]=r
    check(len(rows)==24 and len(by)==12 and all(set(d)==set(VARIANTS) for d in by.values()),"Broken pairing")
    paired=[d for d in by.values() if all(r["matched"] for r in d.values())]
    stable=[d for d in paired if all("error_mm" in r for r in d.values())]
    diffs={}
    for d in stable:
        diffs.setdefault(d["parent"]["group"],[]).append(abs(d["parent"]["error_mm"])-abs(d["conditioned"]["error_mm"]))
    def wins(v):
        other=VARIANTS[1-VARIANTS.index(v)]
        # Unknown optical cases cannot certify a win over an alternative.
        return [d[v]["group"] for d in paired if d[v][key] is True and d[other][key] is False]
    gains=wins("conditioned")
    return dict(matched=len(paired),stable=len(stable),gains=len(gains),losses=len(wins("parent")),
        both_racks=sum(gains.count(g)==2 for g in set(gains)),reduction_by_parent={g:mean(v) for g,v in diffs.items()},
        arms={v:dict(n=sum(r["variant"]==v for r in rows),
               seats=sum(r["variant"]==v and r[key] is True for r in rows),
               unknown=sum(r["variant"]==v and r[key] is None for r in rows),
               mae_mm=mean(abs(d[v]["error_mm"]) for d in stable) if stable else None) for v in VARIANTS})


def sensor():
    ctx=context()
    original_ctx,fit,_,weights=validate()
    calls=load(PRED)
    check(not RESULT.exists() and ctx["bundles"]==original_ctx["bundles"] and
          calls["authority"]==digest(AUTH) and calls["freeze"]==digest(FREEZE),"Order")
    data=[]
    lookup={p["id"]:p for p in calls["rows"]}
    for r in load(SCHEDULE)["rows"]:
        i=r["slot"]
        f=OUT/"slots"/i
        p=lookup[i]
        c={k:v["call"] for k,v in p["calls"].items()}
        ref=dict(seal=p["seal"],consensus=c["visual"]) if c else None
        record=measure(r,ref,digest(AUTH),ctx["place"])
        check(p["seal"]==record["seal"],"Unlinked call")
        motor_check(f,r["variant"],weights,fit)
        obs=observe(f,False)
        tests={}
        if "error_mm" in obs:
            tests=compare(dict(images=True,slot=i,seal=p["seal"],observed=obs["arrival"],
                predictions={"wrist":dict(stable=True,parameters=obs["params"])}))
        data.append(dict(**record,**obs,variant=r["variant"],calls=c,
             independent=p["independent"],consistent=tests.get("wrist",{}).get("consistent")))
    once(SENSOR,dict(forecasts=digest(PRED),fit=digest(FIT),closed_ns=time.time_ns(),
                     summary=summary(data,"Y"),rows=data))


def audit():
    from .audit import grade
    context()
    h=digest(SENSOR)
    d=load(SENSOR)
    check(d["forecasts"]==digest(PRED) and d["closed_ns"]>load(PRED)["locked_ns"] and
          d["summary"]==summary(d["rows"],"Y"),"Unsealed predictions")
    scored=[]
    for r in d["rows"]:
        a=grade(r["slot"],r["seal"])
        scored.append(dict(**r,physical=a["success"],audit=a))
    check(h==digest(SENSOR),"Changed observations")
    once(RESULT,dict(sensor=h,rows=scored,summary=summary(scored,"physical"),scored_ns=time.time_ns()))
    print("Transfer scored")


def run():
    cfg=load(PLAN)
    base=verify_authority("transfer-plan",digest(REG))
    left=datetime.fromisoformat(cfg["deadline"]).timestamp()-time.time()
    prev=REPORT/"boundary-predictions.json"
    check(prev.exists() and not AUTH.exists(),"No repeat")
    if left<cfg["minimum_remaining_s"]:
        once(REPORT/"transfer-deferred.json",dict(seconds=left,plan=digest(REG)))
        print("Insufficient reserve. No execution.")
        return
    key=bind(ROLE,[REG,SCHEDULE,PLAN,prev,LOCK],dict(**base,remaining_s=left))
    for layout in ("IO","OI"):
        log=OUT/"logs"/f"{ROLE}-{layout}-{time.time_ns()}.log"
        with log.open("xb") as out:
            rc=subprocess.run([sys.executable,"-B","-u","-m","training.revision_v21.carry_transfer",layout,key],
                              stdout=out,stderr=subprocess.STDOUT).returncode
        publish(log.with_suffix(".json"),dict(exit=rc,authority=key))
        check(rc==0,"Interrupted collection")
    lock()
    sensor()
    print("Sensor check closed")


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if len(sys.argv)==2:
        {"register":register,"run":run,"lock":lock,"sensor":sensor,"audit":audit}[sys.argv[1]]()
    elif len(sys.argv)==3 and sys.argv[1] in ("IO","OI"):
        try:
            worker(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Unknown action")
