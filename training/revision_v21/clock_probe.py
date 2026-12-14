"""Fit-only paired leave-parent-out timing study. Inputs are causal prefixes."""
from pathlib import Path
import cv2
import numpy as np
from training.revision_v2.contracts import ROOT,check,digest,load,verify
from training.revision_v2.replay import unpack
from .contracts import HERE,OUT,REPORT,once
from .events import reduce_events
from .roles import schedule,require_fit
from .recovery import SLOT

PLAN=ROOT/"plans/revision-v21-clock.json"


def features(q,previous,frame_times,crops):
    # Callers truncate all streams at query. No scene ID, seed or time input.
    t=len(q)-1
    check(len(previous)==t and t>=4 and len(frame_times)==len(crops)>0 and
          np.all(np.diff(frame_times)>0) and 0<=t-frame_times[-1]<=2,"Invalid prefix")
    arm=np.r_[q[-5:].ravel(),previous[-1]].astype(np.float64)
    visual=[cv2.resize(i,(12,12),interpolation=cv2.INTER_AREA) for i in crops[-1,2:4]]
    return [arm,np.array(visual,dtype=np.float64).ravel()/255.]


def example(row):
    require_fit(row)
    folder=OUT/"slots"/row["slot"]
    receipt=load(folder/"seal.json")
    verify(folder,{k:receipt[k] for k in ("motion.npz","images.npz","outcome.json")})
    m=unpack(folder/"motion.npz")
    imgs=unpack(folder/"images.npz")["crops"]
    e=reduce_events(m,load(folder/"outcome.json"))
    for name,t,when,observed in (
        ("opening",e.place_entry,e.O.tick if e.O.value else None,e.O.value is not None),
        ("dip",e.O.tick if e.O.value else None,e.dips[0] if e.dips else None,e.H.value is not None)):
        if t is None:
            continue
        end=int(np.searchsorted(m["frames"],t,side="right"))
        f=features(m["q"][:t+1],m["targets"][:t],m["frames"][:end],imgs[:end])
        delay=None if not observed else int(when-t) if when is not None else 0
        check(delay is None or when is None or delay>0,"Contemporaneous label")
        yield name,dict(slot=row["slot"],group=row["group"],delay=delay),f


def estimate(delays,width):
    check(len(delays)>0 and all(y>=0 for y in delays) and width>0,"Bad timing target")
    yes=np.array([y for y in delays if y>0])
    start=None
    if len(yes):
        starts=np.arange(1,yes.max()+1)
        first=(yes[:,None]-starts)
        start=int(starts[((first>=0)&(first<width)).sum(0).argmax()])
    return len(yes)/len(delays),start


def distance(train,test):
    x=np.stack(train)
    tri=np.triu_indices(len(x),1)
    pair=np.sqrt(((x[tri[0]]-x[tri[1]])**2).mean(1))
    scale=np.median(pair[pair>0]) if (pair>0).any() else 1.
    return np.sqrt(((x-test)**2).mean(1))/scale


def predict(train,q,cfg):
    # No test outcome is passed to the estimator.
    y=np.array([r["delay"] for r,_ in train])
    d=[distance([f[i] for _,f in train],x) for i,x in enumerate(q)]
    rows=[]
    for name,metric in zip(cfg["contrasts"],(None,d[0],d[0]+d[1]),strict=True):
        ii=np.arange(len(y)) if metric is None else np.argsort(metric,kind="stable")[:cfg["k"]]
        check(len(ii)>=cfg["k"],"Too few fit references")
        prob,start=estimate(y[ii],cfg["width"])
        rows.append((name,dict(p=prob,start=start)))
    return dict(rows)


def run():
    cfg=load(PLAN)
    observations=[x for r in schedule(cfg["role"]) if r["slot"]!=SLOT for x in example(r)]
    counts={}
    records=[]
    for name in ("opening","dip"):
        all_rows=[(r,f) for n,r,f in observations if n==name]
        valid=[(r,f) for r,f in all_rows if r["delay"] is not None]
        for row,features_ in all_rows:
            pool=[x for x in valid if x[0]["group"]!=row["group"]]
            preds=predict(pool,features_,cfg)
            records.append(dict(row,task=name,pred=preds,train_n=len(pool)))
        obs=[r for r in records if r["task"]==name and r["delay"] is not None]
        metrics={}
        for m in cfg["contrasts"]:
            loss=[]; hits=used=wasted=0
            by={}
            for r in obs:
                y=r["delay"]; pred=r["pred"][m]; a=pred["start"]
                loss.append((pred["p"]-(y>0))**2)
                by.setdefault(r["group"],[]).append(loss[-1])
                used+=a is not None
                wasted+=a is not None and y==0
                hits+=a is not None and a<=y<a+cfg["width"]
            metrics[m]=dict(brier=float(np.mean(loss)),coverage=hits,allocated=used,wasted=wasted,
                            group_losses={g:float(np.mean(v)) for g,v in by.items()})
        counts[name]=dict(n=len(obs),events=sum(r["delay"]>0 for r in obs),censored=len(all_rows)-len(obs),
                          groups=len({r["group"] for r in obs}),methods=metrics)
        print(name,len(obs),counts[name]["events"],[(round(v["brier"],4),v["coverage"]) for v in metrics.values()])
    once(REPORT/"clock-probe.json",dict(plan=digest(PLAN),source=digest(HERE/"clock_probe.py"),
         parent=digest(REPORT/"timing-check.json"),counts=counts,rows=records))


if __name__=="__main__":
    run()
