"""Independent locks for visual feedback, achieved CARRY error and a later physical audit."""
from collections import Counter, defaultdict
from itertools import product
import sys
import time
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import DEST, check, digest, load, verify
from training.revision_v2.replay import camera
from training.revision_v2.features import wrist_points
from training.revision_v2.actors import point_design
from .contracts import OUT, REPORT, HERE, PARENT, once
from .carry_fit import PLAN, LEDGER, FIT, BASE, TRAIN, TEST, AUTH, LOCK, design, observe
from .carry_probe import CALLS,OPTICS,EXTERNAL
from .contrast_analysis import measure
from .executor import LOG
from .projection_probe import compare
from .journal import verify_authority, consumed
from .inspector_fit import pixels
from .matched_lock import original,a1,isolated as matched,packet,ARMS,FREEZE

VARIANTS=("parent","constant","conditioned")


def validate():
    verify_authority(TRAIN,digest(AUTH))
    ctx=verify_authority(TEST,digest(LOCK))
    verify_authority("inspector-matched-freeze",digest(FREEZE))
    model=load(FIT)
    rows=load(LEDGER)["rows"]
    a,b=[[r for r in rows if r["role"]==role] for role in (TRAIN,TEST)]
    check(len(a)==24 and len(b)==ctx["n"]==72 and not ({r["group"] for r in a}&{r["group"] for r in b}),
          "Lost parents")
    check({r["slot"] for r in a}=={r["slot"] for r in model["rows"]} and ctx["fit"]==digest(FIT),
          "Fit identity mismatch")
    original_state=torch.load(PARENT/"carry.pt",map_location="cpu",weights_only=True)
    weights={}
    for k in VARIANTS:
        path=PARENT if k=="parent" else BASE/k
        check(ctx["bundles"][k]==digest(path/"bundle.json"),"Changed model")
        verify(path,load(path/"bundle.json"))
        state=torch.load(path/"carry.pt",map_location="cpu",weights_only=True)
        w=original_state["endpoint"].clone()
        w[:3,0]+=torch.as_tensor(np.asarray(model["delta_mm"][k])*.001,dtype=w.dtype)
        check(state.keys()==original_state.keys() and
              all(torch.equal(state[s],w if s=="endpoint" else original_state[s]) for s in state),"Unrelated update")
        weights[k]=w
    return ctx,model,b,weights


def lock():
    ctx,model,rows,_=validate()
    check(not CALLS.exists() and not OPTICS.exists() and not EXTERNAL.exists(),"No retrospective calls")
    calls=[]
    with original() as old,a1() as first,matched() as current:
        for r in sorted(rows,key=lambda r:r["slot"]):
            i=r["slot"]
            f=OUT/"slots"/i
            check(consumed(f,r,digest(LOCK)) and load(f/"started.json")["started_ns"]>model["frozen_ns"],
                  "Late fit or missing charge")
            token=dict(id=i,seal=digest(f/"seal.json"))
            a={}
            if load(f/"outcome.json")["status"]=="withdrawn":
                rgb=pixels(f,token)
                c,p=old(packet(rgb))
                a=dict(original=dict(call=c,prob=p),**first(rgb),**current(rgb))
                check(set(a)==set(ARMS),"No paired calls")
            calls.append(dict(**token,calls=a))
    once(CALLS,dict(authority=digest(LOCK),freeze=digest(FREEZE),rows=calls,locked_ns=time.time_ns()))
    print("Closed decisions",len(calls))


def motor_check(f,variant,weights,model):
    info=load(f/"outcome.json")
    check(info["carry_bundle"]==model["bundles"][variant],"Wrong actor")
    if "lift" not in info["boundaries"]:
        return
    wrist=camera(f/"lift-wrist.png")
    planned=float(design(wrist)@np.array(model["delta_mm"][variant]))
    check(abs(planned-info["correction_mm"])<1e-6,"Changed correction")
    log=np.fromfile(f/"motor.bin",dtype=LOG)
    carry=log[log["stage"]==1]
    if not len(carry):
        check(info["status"] in ("abstain","lift_failed"),"Missing CARRY")
        return
    check(abs(planned)<=12,"Range violation")
    # GRU summary ends with two standardized endpoint coordinates. Check them
    # on every CARRY tick, independently of the broker's checkpoint receipt.
    expected=torch.tensor(DEST[:2])+point_design(torch.tensor(wrist_points(wrist)))@weights[variant]
    raw=carry["raw"][:,150:152]
    actual=raw*[.08,.09]+[.42,0.]
    check(np.max(abs(actual-expected.numpy()))<2e-6,"Unauthorized endpoint")


def summaries(rows,key):
    check(len(rows)==len({r["slot"] for r in rows})==72,"Incomplete charge")
    by=defaultdict(dict)
    for r in rows:
        g=(r["group"],r["layout"],r["mode"])
        by[g][r["variant"]]=r
    check(len(by)==24 and all(set(q)==set(VARIANTS) for q in by.values()),"Missing comparison")
    def family(mode,layout=None):
        cells=[q for (_,l,m),q in by.items() if m==mode and layout in (l,None)]
        matched=[q for q in cells if all(r["matched"] for r in q.values())]
        stable=[q for q in matched if all("error_mm" in r for r in q.values())]
        metrics={}
        for v in VARIANTS:
            sub=[q[v] for q in cells]
            errors=[abs(q[v]["error_mm"]) for q in stable]
            metrics[v]=dict(n=len(sub),supported=sum("error_mm" in z for z in sub),
                 consistent=sum(z["consistent"] is True for z in sub),entry=sum(z["A"] is True for z in sub),
                 clear=sum(z["W"] is True for z in sub),seats=sum(z[key] is True for z in sub),
                 unknown=sum(z[key] is None for z in sub),states=dict(Counter(z["status"] for z in sub)),
                 mae_mm=float(np.mean(errors)) if errors else None)
        paired={}
        for v in VARIANTS[:2]:
            winners=[q for q in matched if q["conditioned"][key] is True and q[v][key] is not True]
            lost=[q for q in matched if q[v][key] is True and q["conditioned"][key] is not True]
            differences=defaultdict(list)
            for q in stable:
                differences[q[v]["group"]].append(abs(q[v]["error_mm"])-abs(q["conditioned"]["error_mm"]))
            paired[v]=dict(gains=len(winners),losses=len(lost),parents_gained=len({q[v]["group"] for q in winners}),
                      abs_error_reduction_by_parent={i:float(np.mean(x)) for i,x in differences.items()})
        return dict(n=len(cells),matched=len(matched),stable=len(stable),arms=metrics,paired=paired)
    parents=sorted({g for g,_,_ in by})
    def clean_win(g):
        return all(by[g,l,"flat2"]["conditioned"][key] is True and all(
            by[g,l,"flat2"][v][key] is False for v in VARIANTS[:2]) and
            all(r["matched"] for r in by[g,l,"flat2"].values()) for l in ("IO","OI"))
    both=sum(clean_win(g) for g in parents)
    free=family("free")
    return dict(free=free,flat2=family("flat2"),both_layout_gains=both,
          repeated=bool(both>=2 and len(parents)==6 and free["matched"]==12 and not free["paired"]["parent"]["losses"]),
          by_layout={m+"-"+l:family(m,l) for m,l in product(("free","flat2"),("IO","OI"))})


def sensor():
    ctx,model,rows,weights=validate()
    calls=load(CALLS)
    check(calls["authority"]==digest(LOCK) and calls["freeze"]==digest(FREEZE) and not EXTERNAL.exists(),
          "Uncommitted predictions")
    lookup={r["id"]:r for r in calls["rows"]}
    check(len(lookup)==len(calls["rows"])==72,"Missing predictions")
    cases=[]
    for r in rows:
        i=r["slot"]
        f=OUT/"slots"/i
        predictions=lookup[i]
        c={k:v["call"] for k,v in predictions["calls"].items()}
        ref=dict(seal=predictions["seal"],consensus=c["inspector"]) if c else None
        x=measure(r,ref,digest(LOCK),ctx["place"])
        check(x["seal"]==predictions["seal"],"Changed input")
        motor_check(f,r["variant"],weights,model)
        observed=observe(f,False)
        tests={}
        if "error_mm" in observed:
            tests=compare(dict(images=True,slot=i,seal=x["seal"],observed=observed["arrival"],
                  predictions={"wrist":dict(stable=True,parameters=observed["params"])}))
        cases.append(dict(**x,**observed,variant=r["variant"],calls=c,
                     consistent=tests.get("wrist",{}).get("consistent")))
    once(OPTICS,dict(forecasts=digest(CALLS),fit=digest(FIT),source=digest(HERE/"carry_score.py"),
         rows=cases,summary=summaries(cases,"Y"),closed_ns=time.time_ns()))
    print("Sensor decisions closed")


def external():
    from .audit import grade
    receipt=digest(OPTICS)
    d=load(OPTICS)
    check(d["forecasts"]==digest(CALLS) and d["fit"]==digest(FIT) and
          d["closed_ns"]>load(CALLS)["locked_ns"],"Late decisions")
    data=[]
    for r in d["rows"]:
        result=grade(r["slot"],r["seal"])
        data.append(dict(**r,physical=result["success"],audit=result))
    check(receipt==digest(OPTICS),"Changed measurement")
    opt={}
    for k in ARMS:
        pool=[r for r in data if r["W"] is True and r["O"] is True]
        opt[k]=dict(eligible=len(pool),matrix=dict(Counter(
            ("s" if r["audit"]["object_only"] else "m")+r["calls"][k] for r in pool)))
    once(EXTERNAL,dict(sensor=receipt,scored_ns=time.time_ns(),rows=data,summary=summaries(data,"physical"),
                       reviewers=opt,scope="Motor intervention only. No promotion or revision."))
    print("Closed external score")


if __name__=="__main__":
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    {"lock":lock,"sensor":sensor,"score":external}[sys.argv[1]]()
