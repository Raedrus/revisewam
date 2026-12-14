"""Account for every blocked handoff using the closed optical study only.

No calibration selection, changed threshold, label feedback or setup information
enters the reproduced decision. No physical evaluator or new model is loaded.
"""
from collections import Counter
import numpy as np
from training.revision_v2.contracts import check,digest,load
from .contracts import HERE,REPORT,once
from .handoff_fit import FIT,CAL,RESULT,PRED,ARMS,LEDGER,STORE,ROLES,refs
from .handoff import location,decision
from .access import contrast


def reason(p,q,v,cal,wrist):
    pred=decision(q,p,v,cal,wrist)
    check(pred is p["accepted"],"Prediction drift")
    d=location(q,p["centre_mm"])
    radius=np.linalg.norm(p["sd_mm"])*cal["factor"]
    if not v[0] or (not wrist and not v[1]):
        why="incomplete"
    elif v[2]:
        why="clipped"
    elif p["visible"]<cal["threshold"]:
        why="visibility"
    elif p["held"]<.5:
        why="possession"
    elif d+radius<=10:
        why="accepted" if pred else "joint_gate"
    elif d-radius>10:
        why="outside"
    else:
        why="uncertain"
    return dict(reason=why,distance_mm=d,radius_mm=float(radius))


def summarize(data):
    def rates(rows,arm):
        seen=[r for r in rows if r["valid"] is not None]
        valid=[r for r in seen if r["valid"]]
        invalid=[r for r in seen if not r["valid"]]
        def split(sub):
            return dict(Counter(r[arm]["reason"] for r in sub))
        def interval(items):
            return np.quantile(items,[.1,.5,.9]).tolist() if items else None
        return dict(reached=len(rows),known=len(seen),valid=len(valid),invalid=len(invalid),
           all_reasons=split(rows),valid_reasons=split(valid),invalid_reasons=split(invalid),
           unseen_reasons=split([r for r in rows if r["valid"] is None]),
           radius_mm_q10_q50_q90=interval([r[arm]["radius_mm"] for r in valid]),
           error_mm_q10_q50_q90=interval([r[arm]["error_mm"] for r in valid]),
           inside_radius=sum(r[arm]["error_mm"]<=r[arm]["radius_mm"] for r in seen),
           measured_parents=len({r["group"] for r in seen}))
    seen=[r for r in data if r["valid"] is not None]
    difference=contrast([r["wrist"]["error_mm"]-r["multi"]["error_mm"] for r in seen],
                         [r["group"] for r in seen]) if seen else None
    return dict(wrist_minus_multi_mm=difference,**{arm:rates(data,arm) for arm in ARMS})


def run():
    summary=load(RESULT)
    check(summary["predictions"]==digest(PRED) and load(PRED)["calibration"]==digest(CAL)
          and load(CAL)["fit"]==digest(FIT),"Measurement chain changed")
    assigned={r["slot"]:r for r in load(LEDGER)["rows"] if r["role"]==ROLES[2]}
    rows=[]
    for r,l in zip(summary["rows"],load(PRED)["rows"],strict=True):
        key=r["id"]
        check(key==l["id"] and r["seal"]==l["seal"],"Incorrect reference pairing")
        a=assigned[key]
        q=np.array(l["q"],np.float32)
        rec=dict(slot=key,group=a["group"],mode=a["mode"],intent=a["goal"][0],valid=r["valid"],
                 reference=r["reason"],incumbent=l["incumbent"])
        for arm in ARMS:
            p=l[arm]
            rec[arm]=reason(p,q,l["validity"],load(CAL)["arms"][arm],arm=="wrist")
            rec[arm]["error_mm"]=None if not r["pose"] else float(np.linalg.norm(
                            np.subtract(p["centre_mm"],r["pose"]["centre_mm"])))
        rows.append(rec)
    parts={}
    for role in ROLES:
        base=load(STORE/(role+".json"))["entries"]
        votes=refs(role)
        parts[role]=dict(n=len(base),arrived=len(votes),reasons=dict(Counter(r["reason"] for r in votes)),
                    votes=dict(Counter(r["held"] for r in votes)),
                    reference=digest(STORE/role/"reference.json"),index=digest(STORE/(role+".json")))
    groups={mode:summarize([r for r in rows if r["mode"]==mode]) for mode in ("free","flat2")}
    for k,v in groups.items():
        print(k, v["multi"],"paired error gain",v["wrist_minus_multi_mm"]["estimate"])
    missing=sorted(set(assigned)-{r["slot"] for r in rows})
    once(REPORT/"handoff-diagnosis.json",dict(program=digest(HERE/"handoff_diagnose.py"),
        challenge=digest(RESULT),roles=parts,groups=groups,unreached=missing,rows=rows,
        scope="Closed-study explanation only. No update or threshold selection."))


if __name__=="__main__":
    run()
