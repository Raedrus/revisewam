"""Strictly post-action H2 checks. A separate final operation can open the task scores."""
from collections import Counter
from contextlib import ExitStack
from unittest.mock import patch
import sys
import time
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import check,digest,load
from training.revision_v2.replay import camera
from training.revision_v2.handoff import arrival
from .gate_live import ROLE,BASE,PLAN,AUTH,LEDGER,ARMS,choose
from . import instrument,contrast_analysis,gate_adapter,opening,face_isolation,handoff
from .contracts import REPORT,once
from .opening_score import verify_fit
from .screen import check_motor
from .carry_score import motor_check
from .journal import consumed,verify_authority
from .inspector_fit import pixels
from .events import reduce_events
from .hold_reference import reference,Unseen

PRED=REPORT/"gate-predictions.json"
SENSOR=REPORT/"gate-sensor.json"
RESULT=REPORT/"gate-external.json"


def lock():
    key=digest(AUTH)
    verify_authority(ROLE,key)
    check(not any(p.exists() for p in (PRED,SENSOR,RESULT)),"Late capture")
    rows=[]
    with face_isolation.isolated() as reviewer:
        for r in sorted(load(LEDGER)["rows"],key=lambda z:z["slot"]):
            i=r["slot"]
            f=BASE/"slots"/i
            check(consumed(f,r,key),"Missing attempt")
            t=dict(id=i,seal=digest(f/"seal.json"))
            available=load(f/"outcome.json")["status"]=="withdrawn"
            verdict=reviewer(pixels(f,t)) if available else None
            rows.append(dict(**t,verdict=verdict))
    once(PRED,dict(authority=key,freeze=digest(REPORT/"face-freeze-authority.json"),rows=rows,locked_ns=time.time_ns()))
    print("Frozen feedback",len(rows),flush=True)


def optical(f,q):
    v=lambda name:camera(f/("arrival-"+name+".png"))
    try:
        p=reference(v("workspace"),v("wrist"),v("comparison"),q)
    except Unseen as e:
        return dict(valid=None,reason=str(e))
    d=handoff.location(q,p["centre_mm"])
    return dict(distance_mm=d,valid=handoff.gate(q,d),support=p["overlap"])


def summary(data,key):
    groups={}
    for r in data:
        groups.setdefault((r["group"],r["layout"]),{})[r["gate"]]=r
    check(len(data)==len({x["slot"] for x in data})==64 and len(groups)==32 and
          len({g for g,l in groups})==16 and all(set(d)==set(ARMS) for d in groups.values()),"Incomplete test")
    def subset(layout):
        pairs=[d for (g,l),d in groups.items() if l==layout or layout=="both"]
        valid=[d for d in pairs if all(r["matched"] for r in d.values())]
        out={}
        for v in ARMS:
            a=[d[v] for d in pairs]
            approved=[r for r in a if r["A"] is True]
            evals=[r for r in a if r["decision"] is not None]
            distinct=[r for r in approved if r["decision"]["legacy"] is not True]
            out[v]=dict(n=len(a),entered=len(approved),withdrawn=sum(r["W"] is True for r in a),
                seats=sum(r[key] is True for r in a),unknown=sum(r[key] is None for r in a),
                status=dict(Counter(r["status"] for r in a)),reached=len(evals),
                beyond_legacy=len(distinct),seated_beyond_legacy=sum(r[key] is True for r in distinct),
                invalid_accepted=sum(r["measurement"]["valid"] is False for r in approved),
                unmeasured_accepted=sum(r["measurement"]["valid"] is None for r in approved))
        winners=[d["checked"]["group"] for d in valid if d["checked"][key] is True and d["legacy"][key] is False]
        losses=[d["legacy"]["group"] for d in valid if d["legacy"][key] is True and d["checked"][key] is not True]
        changes={}
        for d in valid:
            changes.setdefault(d["checked"]["group"],[]).append(int(d["checked"][key] is True)-int(d["legacy"][key] is True))
        return dict(arms=out,matched=len(valid),gains=len(winners),losses=len(losses),
                   gaining_parents=len(set(winners)),both=sum(n==2 for n in Counter(winners).values()),
                   by_parent={g:sum(v) for g,v in changes.items()})
    summary={k:subset(k) for k in ("IO","OI","both")}
    summary["repeated"]=bool(summary["both"]["both"]>=2 and
           all(summary[k]["gains"]>=summary[k]["losses"] for k in ("IO","OI")))
    return summary


def sensor():
    key=digest(AUTH)
    ctx=verify_authority(ROLE,key)
    calls=load(PRED)
    check(not RESULT.exists() and calls["authority"]==key and calls["freeze"]==digest(REPORT/"face-freeze-authority.json"),
          "Decision ordering")
    _,fit,weights,_=verify_fit()
    lookup={r["id"]:r for r in calls["rows"]}
    out=[]
    with patch.object(instrument,"OUT",BASE),patch.object(contrast_analysis,"OUT",BASE),gate_adapter.isolated() as gate:
        for r in load(LEDGER)["rows"]:
            i=r["slot"]
            f=BASE/"slots"/i
            m,info,cmd,crops=instrument.read(r,key)
            log=check_motor(f,m,info,cmd,crops,"P1")
            check(info["arm"]=="P1" and info["actor"]==ctx["place"] and not info["engineered_control"] and
                  not log["override"].any(),"Wrong skill")
            motor_check(f,"conditioned",weights,fit)
            decision=None
            measurement=None
            if "arrival" in info["boundaries"]:
                t=info["boundaries"]["arrival"]
                d=load(f/"admission.json")
                recomputed=gate_adapter.read(f,gate)
                old=arrival(camera(f/"arrival-wrist.png"),m["q"][t])
                check(d["tick"]==t and d["assigned"]==r["gate"] and
                      all(d[k]==v for k,v in recomputed.items()) and d["legacy"]==old and
                      d["used"]==info["arrived"]==choose(r["gate"],old,d["checked"]),"Entry decision mismatch")
                check(bool(np.any(m["stage"]==2))==(d["used"] is True) and
                      load(f/"started.json")["started_ns"]<d["decided_ns"]<info["finished"],"PLACE without admission")
                decision=d
                measurement=optical(f,m["q"][t])
            else:
                check(not (f/"admission.json").exists() and not np.any(m["stage"]==2),"No observed entry")
            p=lookup[i]
            check(p["seal"]==digest(f/"seal.json") and bool(p["verdict"])==(info["status"]=="withdrawn"),"Visual call")
            ev=reduce_events(m,info,p["verdict"]["face"] if p["verdict"] else "u")
            out.append(dict(**{k:r[k] for k in ("slot","group","draw","layout","match","gate","mode","goal")},
                seal=p["seal"],commands=len(log),matched=contrast_analysis.verify_match(r,m["q"][0]),
                decision=decision,measurement=measurement,call=ev.S.value,status=info["status"],
                **{k:getattr(ev,k).value for k in "LCAODHWSY"}))
    once(SENSOR,dict(authority=key,forecasts=digest(PRED),rows=out,summary=summary(out,"Y"),
         closed_ns=time.time_ns()))
    print("Gate replay and sensors closed",flush=True)


def audit():
    from . import audit as external
    source=digest(SENSOR)
    s=load(SENSOR)
    check(s["authority"]==digest(AUTH) and s["forecasts"]==digest(PRED) and s["closed_ns"]>load(PRED)["locked_ns"]
          and s["summary"]==summary(s["rows"],"Y"),"Open decision")
    out=[]
    with patch.object(external,"OUT",BASE):
        for r in s["rows"]:
            a=external.grade(r["slot"],r["seal"])
            out.append(dict(**r,audit=a,physical=a["success"]))
    check(source==digest(SENSOR),"Changed during scoring")
    once(RESULT,dict(sensor=source,scored_ns=time.time_ns(),rows=out,summary=summary(out,"physical"),
         scope="Development support family only. No automatic revision or deployment."))


def replay():
    ctx=verify_authority(ROLE,digest(AUTH))
    check(PRED.exists(),"Incomplete collection")
    out=[]
    with patch.object(instrument,"OUT",BASE),ExitStack() as stack:
        b=opening.actor(stack,"conditioned",ctx)
        for r in load(LEDGER)["rows"]:
            if not r["native"]:
                continue
            f=BASE/"slots"/r["slot"]
            m,info,cmd,crops=instrument.read(r,digest(AUTH),native=True)
            log=check_motor(f,m,info,cmd,crops,"P1",b)
            check(not log["override"].any(),"Override")
            out.append(dict(slot=r["slot"],seal=digest(f/"seal.json"),commands=len(log)))
    check(len(out)==4,"Incomplete film cohort")
    once(REPORT/"gate-replay.json",dict(rows=out,authority=digest(AUTH),overrides=0,
                 exact_decisions=sum(r["commands"] for r in out)))


if __name__=="__main__":
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    {"lock":lock,"sensor":sensor,"audit":audit,"replay":replay}[sys.argv[1]]()
