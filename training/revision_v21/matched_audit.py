"""Read only after locked RGB predictions. No controller imports this scorer."""
from collections import defaultdict
from itertools import product
import sys
import time
import numpy as np
from training.revision_v2.contracts import check,digest,load
from training.revision_v2.sensors import tip_pose,finger_gap_m
from .contracts import OUT,REPORT,HERE,once
from .journal import consumed,verify_authority
from .inspector_collect import LEDGER,ALLOC,folder
from .inspector_teacher import object_measure,disjoint
from .inspector_report import summarize,compare
from .matched_lock import ROLES,ARMS,ROOT,PROOF,FREEZE,FIT
from .events import reduce_events
from .instrument import read
from .screen import check_motor


def validate(role):
    check(role in ROLES,"No training audit or other data allowed")
    verify_authority(ALLOC,digest(REPORT/(ALLOC+"-authority.json")))
    verify_authority("inspector-matched-freeze",digest(FREEZE))
    pred=REPORT/(role+"-predictions.json")
    enrollment=ROOT/(role+".json")
    a,p=load(enrollment),load(pred)
    check(p["proof"]==digest(PROOF) and p["freeze"]==digest(FREEZE) and p["source"]==digest(enrollment)
          and p["role"]==role and p["n"]==128 and p["locked_ns"]>load(FIT)["frozen_ns"],"Prediction lock")
    ctx=verify_authority(role,a["authority"])
    all_rows=load(LEDGER)["rows"]
    rows=[r for r in all_rows if r["role"]==role]
    disjoint(rows,[r for r in all_rows if r["role"]!=role])
    check(len(rows)==len({r["slot"] for r in rows})==ctx["n"]==128,"Missing starts")
    expected={}
    for r in rows:
        f=folder(r)
        check(consumed(f,r,a["authority"]),"Incomplete execution")
        start=load(f/"started.json")
        check(load(FIT)["frozen_ns"]<start["started_ns"]<p["locked_ns"],"Wrong ordering")
        if role==ROLES[0] or load(f/"outcome.json")["status"]=="withdrawn":
            expected[r["slot"]]=digest(f/"seal.json")
    check(expected=={t["id"]:t["seal"] for t in a["items"]} and
          len(expected)==len(a["items"])==len(p["rows"]),"Missing observations")
    for z,t in zip(p["rows"],a["items"],strict=True):
        check(t==dict(id=z["id"],seal=z["seal"]) and all(z[k]["call"] in ("s","m","u") for k in ARMS),
              "Missing paired predictions")
    return rows,a["authority"],ctx,{z["id"]:z for z in p["rows"]},digest(pred)


def offline(role):
    # Freeze even the sensor-only credit trace before reading a single grade.
    rows,key,ctx,seen,lock=validate(role)
    cases=[]
    staged=role==ROLES[0]
    for r in rows:
        i=r["slot"]
        f=folder(r)
        case=dict(slot=i,group=r["group"],layout=r["layout"],graded=i in seen,
                  seal=digest(f/"seal.json"),credit=dict.fromkeys(ARMS,False))
        if i in seen:
            p=seen[i]
            case["calls"]={k:p[k]["call"] for k in ARMS}
            case["predicted"]={k:p[k].get("range_mm") for k in ("near","top","dense")}
        if staged:
            q=np.array(load(f/"encoders.json"),np.float32)
            case.update(status="staged",commands=0,eligible=True)
        else:
            m,info,cmd,crops=read(r,key)
            check(info["arm"]=="P1" and info["actor"]==ctx["bundle"] and not info["engineered_control"],
                  "Changed action authority")
            log=check_motor(f,m,info,cmd,crops,"P1")
            q=m["q"][-1]
            e=reduce_events(m,info)
            case.update(status=info["status"],commands=len(log),eligible=e.O.value is True and e.W.value is True,
                        O=e.O.value,W=e.W.value)
            if i in seen:
                for k in ARMS:
                    case["credit"][k]=reduce_events(m,info,case["calls"][k]).Y.value is True
            else:
                check(not case["eligible"],"No images for eligible withdrawal")
        case.update(tip_mm=(tip_pose(q)[0]*1000).tolist(),gap_mm=float(1000*finger_gap_m(q)))
        cases.append(case)
    out=REPORT/(role+"-sensor.json")
    once(out,dict(predictions=lock,source=digest(HERE/"matched_audit.py"),role=role,rows=cases))
    return out


def pair_summary(rows,arm):
    matched=[]
    candidates=0
    for g in sorted({x["group"] for x in rows}):
        eligible=[r for r in rows if r["group"]==g and r["eligible"] and r["clear"]]
        for s,m in product([r for r in eligible if r["seat"]],[r for r in eligible if r["slight"]]):
            candidates+=1
            delta=np.linalg.norm(np.subtract(s["tip_mm"],m["tip_mm"]))
            gap=abs(s["gap_mm"]-m["gap_mm"])
            if delta<=1 and gap<=1:
                matched.append((g,float(delta),gap,s["calls"][arm]+m["calls"][arm]))
    return dict(available=candidates,matched=len(matched),groups=len({k[0] for k in matched}),
        correct=sum(k[-1]=="sm" for k in matched),false_perch=sum(k[-1][1]=="s" for k in matched),
        unresolved=sum("u" in k[-1] for k in matched),max_tip=max((k[1] for k in matched),default=None),
        max_gap=max((k[2] for k in matched),default=None))


def clustered(rows,arm):
    # Resample whole parents. Siblings, views and intervention levels are not independent.
    grouped=defaultdict(list)
    for r in rows:
        if r["eligible"]:
            a=r["calls"][arm]
            grouped[r["group"]].append([1,int(a!="u"),int(r["seat"]),int(a=="s" and r["seat"]),
                  int(not r["seat"]),int(a=="s" and not r["seat"]),int(a=="s"),int(a=="m" and not r["seat"])])
    ids=sorted({r["group"] for r in rows})
    units=np.stack([np.sum(grouped[k],axis=0) if grouped[k] else np.zeros(8) for k in ids])
    sums=units[np.random.default_rng(5217).integers(0,len(ids),size=(10000,len(ids)))].sum(1).T
    def interval(x,y):
        mask=y>0
        return dict(valid=int(mask.sum()),limits=np.quantile(x[mask]/y[mask],[.025,.975]).tolist() if mask.any() else None)
    n,accepted,pos,tp,neg,fp,called,tn=sums
    return dict(coverage=interval(accepted,n),found=interval(tp,pos),false_per_negative=interval(fp,neg),
                false_per_call=interval(fp,called),accepted_agreement=interval(tp+tn,accepted))


def describe(rows,staged):
    out={}
    for k in ARMS:
        a=summarize(rows,k)
        if staged:
            for key in ("credited","false_credit","lost_credit","physical"):
                del a[key]
        a["matched"]=pair_summary(rows,k)
        a["whole_parent_intervals"]=clustered(rows,k)
        if k in ("near","top","dense"):
            use=[r for r in rows if r["eligible"] and r["predicted"][k] is not None]
            a["high_mae_mm"]=float(np.mean([abs(r["predicted"][k][1]-r["mm"][1]) for r in use])) if use else None
            a["supported"]=len(use)
        out[k]=a
    return out


def score(role):
    path=offline(role)
    lock=digest(path)
    cases=load(path)["rows"]
    staged=role==ROLES[0]
    for c in cases:
        if not c["graded"]:
            c["physical"]=False
            continue
        src=(ROOT if staged else OUT)/"audit_only"/(c["slot"]+".json")
        a=load(src)
        q=np.array(a["q"],np.float32)
        check(a["seal"]==c["seal"] and np.allclose(tip_pose(q)[0]*1000,c["tip_mm"],rtol=0,atol=1e-5)
                and abs(1000*finger_gap_m(q)-c["gap_mm"])<1e-5,"Detached score")
        c.update(**object_measure(a),audit=digest(src))
        if not staged:
            check(not c["eligible"] or c["clear"],"Unclear gripper in eligible set")
    summary=describe(cases,staged)
    by={k:describe([c for c in cases if c["layout"]==k],staged) for k in ("IO","OI")}
    check(lock==digest(path),"Sensor credit changed")
    once(REPORT/(role+"-external.json"),dict(source=digest(HERE/"matched_audit.py"),sensor=lock,
         role=role,staged=staged,rows=cases,summary=summary,by_layout=by,
         paired={k:compare(cases,k,"dense") for k in ("original","inspector","binary")},
         note="Controlled insert study. Descriptive clustered intervals may degenerate at zero. No promotion."))
    for k,y in summary.items():
        print(k,y["eligible"],y["matched"])


if __name__=="__main__":
    score(sys.argv[1])
