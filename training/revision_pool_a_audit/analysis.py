"""Apply the fixed retrieval tests to each observation, with disjoint session support."""
import csv
import numpy as np
from training.revision_stage2.predict import _arrival
from .common import (OUT,PRIOR,ROOT,HERE,REPORT,POOL,STOPS,N,read,table,load,store,hashes,
                     require,verify)
from .geometry import CROP,POSE
from .measure import FINGERS
from .neighbors import operators,errors,squared,passes,gain


def extract(rows):
    cache=load(PRIOR/"cache.pt")
    a=cache["archive"]
    views=dict(start=np.concatenate([a[k].numpy() for k in ("ws","wr")],1),rgb=a["rgb"].numpy(),
               **{f"code{s}":cache["hybrid"][s]["archive"].numpy() for s in range(3)})
    targets={k:np.array([float(r[k]) for r in rows]) for k in FINGERS+CROP+POSE}
    targets["hand_rgb"]=np.stack([_arrival(POOL/"trials"/r["trial"]).wrist.numpy().flatten() for r in rows])
    targets["hand_dino"]=a["hand"].flatten(1).numpy()
    return {k:squared(x) for k,x in views.items()},targets


def describe(rows,targets,session,cell,stop):
    result=[]
    for k,y in targets.items():
        if y.ndim!=1:
            continue
        valid=np.array([r["valid"]=="True" or k not in POSE for r in rows])
        if k in FINGERS:
            stress=np.array([float(r["tick_range_"+k]) for r in rows])
        else:
            stress=np.abs(y-np.array([float(r["strict_"+k]) for r in rows]))
        for name,mask in (("train",np.arange(len(y))<N),("development",np.arange(len(y))>=N)):
            take=mask&valid
            z=y[take]
            def scatter(groups):
                g=groups[take]
                return float(np.std(z-np.array([z[g==i].mean() for i in g])))
            trip=(y.reshape(-1,3))
            ok=take.reshape(-1,3)
            row=dict(metric=k,split=name,n=len(z),minimum=z.min(),p10=np.percentile(z,10),median=np.median(z),
                p90=np.percentile(z,90),maximum=z.max(),cell_sd=scatter(cell),matched_sd=scatter(cell*3+stop),
                stress_median=np.median(stress[take]),stress_p90=np.percentile(stress[take],90),
                lift_arrival_n=None,lift_arrival_median_abs=None,lift_arrival_corr=None)
            for a,b in ((0,2),(1,2)):
                pair=ok[:,a]&ok[:,b]
                tag=STOPS[a]+"_free"
                row[tag+"_pairs"]=int(pair.sum())
                row[tag+"_median_abs"]=np.median(abs(trip[pair,a]-trip[pair,b])) if pair.any() else None
            if k in POSE:
                lift=np.array([float(r["lift_"+k]) for r in rows])
                keep=take&np.array([r["lift_valid"]=="True" for r in rows])
                row.update(lift_arrival_n=int(keep.sum()),lift_arrival_median_abs=np.median(abs(lift[keep]-y[keep])),
                           lift_arrival_corr=np.corrcoef(lift[keep],y[keep])[0,1])
            result.append(row)
    table("variation.csv",result)


def summaries(key,mode,err,supported,session,cell,ref):
    devs=sorted(set(session[~ref]))
    masks=dict(train=ref,development=~ref,dev0=session==devs[0],dev1=session==devs[1])
    sets=masks|{"session_"+s:session==s for s in sorted(set(session))}
    for split in ("train","development"):
        for i in range(6):
            sets[f"{split}_cell{i}"]=masks[split]&(cell==i)
    records=[]
    gains={k:{} for k in ("raw","seed0","seed1","seed2")}
    for name,sub in sets.items():
        ix=sub&supported
        data={k:float(x[ix].mean()) if ix.any() else None for k,x in err.items()}
        records.append(dict(metric=key,control=mode,scope=name,n=int(ix.sum()),total=int(sub.sum()),**data))
        if name in masks:
            def ratio(a,b):
                return gain(data[a],data[b]) if ix.any() else None
            gains["raw"][name]={k:ratio("mean",f"start_{k}") for k in (1,3)}
            for s in range(3):
                gains[f"seed{s}"][name]={k:ratio(f"resid{s}_{k}_mean",f"resid{s}_{k}_start") for k in (1,3)}
    status={k:passes(v) for k,v in gains.items()}
    line=dict(metric=key,control=mode,coverage=int(supported.sum()),**status)
    for k,v in gains.items():
        for name in masks:
            for neighbors in (1,3):
                line[f"{k}_{name}_gain{neighbors}"]=v[name][neighbors]
    return records,line


def main():
    verify(ROOT,read(OUT/"measured.json")["files"])
    with (REPORT/"measurements.csv").open() as f:
        rows=list(csv.DictReader(f))
    session=np.array([r["session"] for r in rows])
    cell=np.array([int(r["cell"]) for r in rows])
    stop=np.array([STOPS.index(r["stop"]) for r in rows])
    ref=np.arange(len(rows))<N
    require(len(rows)==180 and not set(session[ref])&set(session[~ref]),"Session overlap")
    dist,targets=extract(rows)
    describe(rows,targets,session,cell,stop)
    stored={}
    results,screen,detail=[],[],[]
    for mode,stratum in (("cell",cell),("same_stop",cell*3+stop)):
        for key,y in targets.items():
            valid=np.array([k["valid"]=="True" or key not in POSE for k in rows])
            if (mode,key in POSE) not in stored:
                stored[mode,key in POSE]=operators(dist,valid,session,stratum,ref)
            op,supported=stored[mode,key in POSE]
            err=errors(op,supported,y)
            data,line=summaries(key,mode,err,supported,session,cell,ref)
            results.extend(data)
            screen.append(line)
            for i,r in enumerate(rows):
                detail.append(dict(metric=key,control=mode,trial=r["trial"],supported=bool(supported[i]),
                    **{k:float(z[i]) if supported[i] else None for k,z in err.items()}))
    outcomes={}
    for key in targets:
        matched=[s for s in screen if s["metric"]==key]
        complete=all(s["coverage"]==180 for s in matched)
        raw=all(s["raw"] for s in matched)
        seeds=[i for i in range(3) if all(s[f"seed{i}"] for s in matched)]
        outcomes[key]=dict(complete=complete,raw_both=raw,residual_seeds_both=seeds,
            lead=complete and raw and len(seeds)>=2)
    for name,data in (("errors",detail),("retrieval",results),("screen",screen)):
        table(name+".csv",data)
    store(REPORT/"decision.json",outcomes)
    store(OUT/"retrieval.json",hashes([OUT/"measured.json",HERE/"analysis.py",HERE/"neighbors.py",
        *[REPORT/name for name in ("screen.csv","retrieval.csv","variation.csv","errors.csv","decision.json")]]))
    print(outcomes)


if __name__=="__main__":
    main()
