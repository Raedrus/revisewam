"""Reconstruct the frozen demonstration baseline for stage-blind queries only."""
from collections import Counter
from dataclasses import asdict
import random
import numpy as np
from training.revision_v2.contracts import ROOT,REPORT as PREV,check,digest,load,verify
from training.revision_v2.registry import scheduled
from training.revision_v2.replay import unpack
from training.revision_v2_progress.model import Reading,OPTIONS,ProgressModel
from training.revision_v2_progress.shadow import PLAN as LEGACY,sample
from .contracts import OLD,OUT,REPORT,HERE,once
from .journal import bind,verify_authority

PLAN=ROOT/"plans/revision-v21-routing-audit.json"
SOURCE=REPORT/"actor_qualify.json"
ROLE="progress_audit"


def history():
    check(digest(LEGACY)==load(PLAN)["source"],"Unregistered baseline")
    cfg=load(LEGACY)
    refs=PREV/"ledgers/acquisition.json"
    known={x["slot"]:x["trial"] for x in load(refs)["episodes"]}
    groups=set()
    subsets=[]
    for split in ("train_draws","calibration_draws"):
        lo,hi=cfg[split]
        rows=[r for r in scheduled() if r["role"]==cfg["role"] and lo<=r["draw"]<=hi]
        g={r["group"] for r in rows}
        check(len(rows)==7*(hi-lo+1) and not g&groups,"Incorrect demonstrations")
        groups.update(g)
        subsets.append(rows)
        for r in rows:
            check(digest(OLD/"slots"/r["slot"]/"seal.json")==known[r["slot"]],"Different demonstration")
    return cfg,subsets


def references(cfg,rows):
    train=[z for r in rows[0] for z in sample(r)[0]]
    cal=[(x,y) for r in rows[1] for x,y,_ in sample(r)[0]]
    kw=dict(k=cfg["neighbors"],horizon=cfg["horizon"],discount=cfg["discount"])
    return ProgressModel(train,cal,**kw),ProgressModel(train,cal,shuffle_seed=cfg["seed"],**kw)


def cases(record):
    f=OUT/"slots"/record["slot"]
    check(digest(f/"seal.json")==record["seal"],"Different source trial")
    seal=load(f/"seal.json")
    verify(f,{k:seal[k] for k in ("outcome.json","motion.npz","images.npz")})
    b=load(f/"outcome.json")["boundaries"]
    m=unpack(f/"motion.npz")
    views=unpack(f/"images.npz")["crops"]
    joints=np.vstack((m["initial"][:-1],m["q"]))
    def query(t):
        i=int(np.searchsorted(m["frames"],t,side="right"))-1
        check(i>=0 and 0<=t-m["frames"][i]<3,"Stale image")
        return Reading(views[i].copy(),joints[t:t+5].copy())
    times=[b[k] for k in ("start","lift","arrival","withdrawal")]
    check(all(t in m["frames"] for t in times),"Missing fresh entry exposure")
    return [(k,query(t)) for k,t in zip(OPTIONS,times,strict=True)]+[
        ("interior",query(i+(j-i)//3)) for i,j in zip(times,times[1:])]


def predict(model,shuffled,reading):
    check(type(reading) is Reading,"No task metadata admitted")
    p=model.decide(reading)
    alt=shuffled.decide(reading)
    check(p.supported==alt.supported,"Control changed support")
    return dict(prediction=asdict(p),shuffled=asdict(alt),nearest=model.direct(reading))


def summarize(rows):
    return dict(n=len(rows),abstain=sum(t["prediction"]["option"]=="abstain" for t in rows),
        multi_motor=sum(sum(t["prediction"]["supported"][:3])>1 for t in rows),
        changed=sum(t["prediction"]["option"]!=t["shuffled"]["option"] for t in rows),
        predicted=dict(Counter(t["prediction"]["option"] for t in rows)),
        direct=dict(Counter(t["nearest"] for t in rows)),
        shuffled=dict(Counter(t["shuffled"]["option"] for t in rows)))


def run():
    cfg,banks=history()
    d=load(SOURCE)
    check(len(d["rows"])==42 and d["passed"],"Closed independent role required")
    verify_authority("actor_qualify",d["authority"])
    src=[PLAN,LEGACY,SOURCE,PREV/"ledgers/acquisition.json",HERE/"route_baseline.py",
        ROOT/"training/revision_v2_progress/model.py",ROOT/"training/revision_v2_progress/shadow.py"]
    key=bind(ROLE,src,dict(fit=len(banks[0]),cal=len(banks[1]),updates=False,offline=True))
    model,control=references(cfg,banks)
    items=[(r["slot"],name,x) for r in d["rows"] for name,x in cases(r)]
    random.Random(load(PLAN)["order_seed"]).shuffle(items)
    rows=[dict(slot=slot,reference=name,**predict(model,control,x)) for slot,name,x in items]
    edges=[r for r in rows if r["reference"]!="interior"]
    metric=dict(ordered_agreement=sum(r["reference"]==r["prediction"]["option"] for r in edges),
       direct_agreement=sum(r["reference"]==r["nearest"] for r in edges),
       shuffled_agreement=sum(r["reference"]==r["shuffled"]["option"] for r in edges),
       **summarize(edges))
    by={k:summarize([r for r in rows if r["reference"]==k]) for k in (*OPTIONS,"interior")}
    once(REPORT/"progress-transfer.json",dict(authority=key,source=digest(SOURCE),metrics=metric,by=by,
         rows=[dict(r,**{name:{k:list(v) if k!="expected_endpoint" and isinstance(v,tuple) else
                 [list(t) for t in v] if k=="expected_endpoint" else v for k,v in r[name].items()}
                 for name in ("prediction","shuffled")}) for r in rows]))
    print(metric,by)


if __name__=="__main__":
    run()
