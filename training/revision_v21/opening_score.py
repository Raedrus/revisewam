"""Held-out CARRY endpoint adjustment. No motor is selected from this study."""
from contextlib import ExitStack
from collections import Counter
from statistics import mean
from unittest.mock import patch
import sys
import time
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import check, digest, load, verify
from . import instrument, contrast_analysis, carry_fit
from .contracts import REPORT, PARENT, once
from .journal import consumed, verify_authority
from .opening import AUTH, LOCK, LEDGER, BASE, TRAIN, TEST, FIT, ARMS, folder, actor, wire, sample
from .screen import check_motor
from .carry_score import motor_check
from .matched_lock import FREEZE, original, a1, isolated as matched, packet, ARMS as READERS
from .inspector_fit import pixels
from .reference import BoundaryRead

PRED=REPORT/"opening-predictions.json"
SENSOR=REPORT/"opening-sensor.json"
RESULT=REPORT/"opening-external.json"


def verify_fit():
    verify_authority(TRAIN,digest(AUTH))
    ctx=verify_authority(TEST,digest(LOCK))
    fit=load(FIT)
    check(fit["max_abs_delta"]<1e-7 and ctx["bundles"]==fit["bundles"] and
          fit["authority"]==digest(AUTH) and fit["solver"]["n"]>=18,"Unverified fit")
    original_state=torch.load(PARENT/"carry.pt",map_location="cpu",weights_only=True)
    weights={}
    for v in ARMS:
        d=folder(v)
        check(digest(d/"bundle.json")==ctx["bundles"][v],"Bundle changed")
        verify(d,load(d/"bundle.json"))
        state=torch.load(d/"carry.pt",map_location="cpu",weights_only=True)
        w=original_state["endpoint"].clone()
        w[:3,0]+=torch.as_tensor(np.array(fit["delta_mm"][v])*.001,dtype=w.dtype)
        check(set(state)==set(original_state) and all(torch.equal(state[k],w if k=="endpoint" else
            original_state[k]) for k in state),"Unrelated change")
        weights[v]=w
    rows=load(LEDGER)["rows"]
    old={r["group"] for r in rows if r["role"]==TRAIN}
    new=[r for r in rows if r["role"]==TEST]
    check(len(new)==72 and len(old)==12 and all(r["group"] not in old for r in new),"Shared parent")
    return ctx,fit,weights,new


def lock():
    _,fit,_,rows=verify_fit()
    verify_authority("inspector-matched-freeze",digest(FREEZE))
    check(not any(f.exists() for f in (PRED,SENSOR,RESULT)),"Closed comparison")
    reference=BoundaryRead()
    output=[]
    with original() as old,a1() as broad,matched() as detailed:
        for r in sorted(rows,key=lambda z:z["slot"]):
            i=r["slot"]
            f=BASE/"slots"/i
            check(consumed(f,r,digest(LOCK)) and load(f/"started.json")["started_ns"]>fit["frozen_ns"],"Reuse")
            t=dict(id=i,seal=digest(f/"seal.json"))
            calls={}
            extra=None
            if load(f/"outcome.json")["status"]=="withdrawn":
                rgb=pixels(f,t)
                c,p=old(packet(rgb))
                calls=dict(original=dict(call=c,prob=p),**broad(rgb),**detailed(rgb))
                extra=reference(rgb[2],rgb[3])[0]
                check(set(calls)==set(READERS),"Incomplete optical panel")
            output.append(dict(**t,calls=calls,independent=extra))
    once(PRED,dict(authority=digest(LOCK),freeze=digest(FREEZE),rows=output,locked_ns=time.time_ns()))
    print("Locked optical predictions",len(output),flush=True)


def summary(rows,key):
    groups={}
    for r in rows:
        groups.setdefault((r["group"],r["layout"],r["mode"]),{})[r["variant"]]=r
    check(len(rows)==72 and len(groups)==24 and all(set(v)==set(ARMS) for v in groups.values()),"Missing trio")
    def by_mode(m):
        allrows=[x for (_,_,mode),x in groups.items() if mode==m]
        good=[g for g in allrows if all(r["matched"] for r in g.values())]
        out=dict(matched=len(good),arms={},paired={})
        for v in ARMS:
            a=[d[v] for d in allrows]
            out["arms"][v]=dict(n=len(a),status=dict(Counter(r["status"] for r in a)),
                seats=sum(r[key] is True for r in a),unknown=sum(r[key] is None for r in a),
                clear=sum(r["W"] is True for r in a),requests=sum(r["D"] is True for r in a))
        for field in ("arrival_mm","request_mm"):
            usable=[d for d in good if all(r[field] is not None for r in d.values())]
            stats={}
            for v in ARMS:
                x=[d[v][field] for d in usable]
                stats[v]=dict(coverage=sum(d[v][field] is not None for d in allrows),
                    signed=mean(x) if x else None,mae=mean(map(abs,x)) if x else None)
            out[field]=dict(stable=len(usable),metrics=stats)
        for v in ARMS[:2]:
            out["paired"][v]=dict(gains=sum(d["conditioned"][key] is True and d[v][key] is False for d in good),
               losses=sum(d[v][key] is True and d["conditioned"][key] is not True for d in good))
        return out
    both=0
    for g in {k[0] for k in groups}:
        if all(all(r["matched"] for r in groups[g,l,"flat2"].values()) and
               groups[g,l,"flat2"]["conditioned"][key] is True and
               all(groups[g,l,"flat2"][v][key] is False for v in ARMS[:2]) for l in ("IO","OI")):
            both+=1
    free=by_mode("free")
    support=by_mode("flat2")
    mm=support["request_mm"]["metrics"]
    return dict(free=free,flat2=support,both_racks=both,
          lower_support_error=bool(support["request_mm"]["stable"] and
              all(mm["conditioned"]["mae"]<mm[v]["mae"] for v in ARMS[:2])),
          repeated=both>=2 and free["matched"]==12 and free["paired"]["arrival"]["losses"]==0)


def sensor():
    ctx,fit,weights,rows=verify_fit()
    p=load(PRED)
    check(not RESULT.exists() and p["authority"]==digest(LOCK) and p["freeze"]==digest(FREEZE),"Closed study")
    index={v["id"]:v for v in p["rows"]}
    measured=[]
    with patch.object(instrument,"OUT",BASE),patch.object(contrast_analysis,"OUT",BASE):
        for r in rows:
            i=r["slot"]
            f=BASE/"slots"/i
            x=index[i]
            c={k:v["call"] for k,v in x["calls"].items()}
            ref=dict(seal=x["seal"],consensus=c["visual"]) if c else None
            q=contrast_analysis.measure(r,ref,digest(LOCK),ctx["place"])
            check(q["seal"]==x["seal"],"Detached call")
            motor_check(f,r["variant"],weights,fit)
            arrival=carry_fit.observe(f,False)
            blob=wire(f,False)
            sample_at_request=sample(blob) if blob else None
            measured.append(dict(**q,calls=c,independent=x["independent"],variant=r["variant"],
                    arrival_mm=arrival.get("error_mm"),request_mm=-sample_at_request[1] if sample_at_request else None,
                    preopening_wire=digest(blob) if blob else None))
    once(SENSOR,dict(authority=digest(LOCK),forecasts=digest(PRED),fit=digest(FIT),rows=measured,
                    summary=summary(measured,"Y"),closed_ns=time.time_ns()))
    print("Optical performance closed",flush=True)


def audit():
    from . import audit as reviewer
    h=digest(SENSOR)
    s=load(SENSOR)
    check(s["forecasts"]==digest(PRED) and s["closed_ns"]>load(PRED)["locked_ns"] and
          s["fit"]==digest(FIT) and s["summary"]==summary(s["rows"],"Y"),"Incomplete decision")
    out=[]
    with patch.object(reviewer,"OUT",BASE):
        for r in s["rows"]:
            grade=reviewer.grade(r["slot"],r["seal"])
            out.append(dict(**r,physical=grade["success"],audit=grade))
    check(h==digest(SENSOR),"Changed sensor decision")
    once(RESULT,dict(sensor=h,rows=out,summary=summary(out,"physical"),scored_ns=time.time_ns(),
                     disposition="Motor diagnostic only. No promotion or tuning."))
    print("External read closed",flush=True)


def replay():
    ctx,_,_,rows=verify_fit()
    check(PRED.is_file(),"Unfinished collection")
    proof=[]
    with patch.object(instrument,"OUT",BASE):
        for v in ARMS:
            with ExitStack() as stack:
                b=actor(stack,v,ctx)
                for r in (z for z in rows if z["variant"]==v and z["native"]):
                    f=BASE/"slots"/r["slot"]
                    m,info,cmd,crops=instrument.read(r,digest(LOCK))
                    check(info["actor"]==b.identity and ctx["bundles"][v]==info["carry_bundle"],"Handoff altered")
                    log=check_motor(f,m,info,cmd,crops,"P1",b)
                    check(not log["override"].any(),"Override")
                    proof.append(dict(slot=r["slot"],seal=digest(f/"seal.json"),commands=len(log),
                          exposure_index=digest(f/"exposures.json"),motor=digest(f/"motor.bin")))
    check(len(proof)==12,"Missing native execution")
    once(REPORT/"opening-replay.json",dict(authority=digest(LOCK),rows=proof,overrides=0,
         exact_decisions=sum(z["commands"] for z in proof)))


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    {"lock":lock,"sensor":sensor,"audit":audit,"replay":replay}[sys.argv[1]]()
