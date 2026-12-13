"""Registered physical, forecast and v3 residual checks. One unit per start."""
import csv
from collections import Counter
import numpy as np
from training.revision_pool_a_audit.geometry import POSE,CROP
from training.revision_pool_a_audit.neighbors import operators,errors,squared,gain
from .protocol import checked,OUT,ROOT,REPORT,HERE,MODES,GAPS,read,verify,require,hashes
from .measure import table,store

CONTRASTS={"offset":("yaw_deg",.3),"raised":("pitch_deg",.6)}
HAND=("gap_mm","asymmetry_mm",*CROP)
CODES=tuple(f"code{s}_{k}" for s in range(3) for k in range(4))


def cell(records):
    require(len(records)==3 and {int(r["rep"]) for r in records}=={0,1,2},"Three distinct repeats")
    row={k:records[0][k] for k in ("scene","mode","gap","block")}
    row.update(arrivals=sum(int(r["arrived"]) for r in records))
    for prefix in ("","strict_","lift_"):
        row[prefix+"n"]=sum(r[prefix+"valid"]=="True" for r in records)
    row["usable"]=int(row["arrivals"]==3 and all(row[k]==3 for k in ("n","lift_n","strict_n")))
    for k in [*POSE,*("strict_"+k for k in POSE),*("lift_"+k for k in POSE),*HAND,*CODES]:
        x=[float(r[k]) for r in records if r.get(k) not in (None,"")]
        valid=row["usable"] if k not in HAND+CODES else row["arrivals"]==3
        row[k]=float(np.median(x)) if len(x)==3 and valid else None
        if k in POSE+HAND:
            for tag,op in (("min",min),("max",max),("range",np.ptp)):
                row[k+"_"+tag]=float(op(x)) if row[k] is not None else None
    return row


def contrast(kind,base,test,color):
    axis,limit=CONTRASTS[kind]
    out=dict(block=base["block"],gap=base["gap"],mode=kind,metric=axis,threshold=limit,complete=False,
             lift=None,arrival=None,strict=None,color=None,offset_change_mm=None,control_range=None,
             changed_range=None,separation=None,nuisance_ok=False,passes=False,direction=0)
    if base["usable"] and color["usable"]:
        out["color"]=color[axis]-base[axis]
        out["nuisance_ok"]=abs(out["color"])<limit
    if out["color"] is None or not test["usable"]:
        return out
    a=test[axis]-base[axis]
    d=int(np.sign(a))
    high,low=(test,base) if d>0 else (base,test)
    sep=high[axis+"_min"]-low[axis+"_max"]
    lift=test["lift_"+axis]-base["lift_"+axis]
    strict=test["strict_"+axis]-base["strict_"+axis]
    travel=test["longitudinal_mm"]-base["longitudinal_mm"]
    r1,r2=base[axis+"_range"],test[axis+"_range"]
    ok=(min(d*x for x in (a,lift,strict))>=limit and sep>0 and
        abs(a)>max(r1,r2,2*abs(out["color"])) and abs(travel)<=2)
    out.update(complete=True,lift=lift,arrival=a,strict=strict,offset_change_mm=travel,
               control_range=r1,changed_range=r2,separation=sep,passes=ok,direction=d if ok else 0)
    return out


def physical(records):
    sides=[]
    for gap in GAPS:
        rr=[x for x in records if int(x["gap"])==gap]
        require(len(rr)==4 and len({r["block"] for r in rr})==4,"Missing blocks")
        counts=Counter(x["direction"] for x in rr)
        color=sum(x["nuisance_ok"] for x in rr)
        direction=1 if counts[1]>=3 else -1 if counts[-1]>=3 else 0
        sides.append(dict(gap=gap,positive=counts[1],negative=counts[-1],nuisance_ok=color,
                          direction=direction,passed=bool(direction and color>=3)))
    return dict(by_gap=sides,passed=all(x["passed"] for x in sides) and sides[0]["direction"]==sides[1]["direction"])


def summarize_gain(base,pred,blocks,mask):
    n=int(mask.sum())
    def mean(a):
        return float(np.mean(a)) if len(a) else None
    delta=[mean((base-pred)[mask&(blocks==k)]) for k in range(1,5)]
    b,p=mean(base[mask]),mean(pred[mask])
    ratio=gain(b,p) if n else None
    positive=sum(x is not None and x>0 for x in delta)
    return dict(n=n,reference=b,mae=p,gain=ratio,positive_blocks=positive,
                **{f"block_{i+1}_improvement":x for i,x in enumerate(delta)},
                passed=n==16 and ratio is not None and ratio>=.1 and positive>=3)


def retrieve(cells):
    ids=read(OUT/"issued.json")["ids"]
    require([c["scene"] for c in cells]==ids,"Feature alignment")
    with np.load(OUT/"start-features.npz") as arr:
        start={k:arr[k] for k in arr.files}
    blocks=np.array([int(r["block"]) for r in cells])
    gaps=np.array([int(r["gap"]) for r in cells])
    modes=np.array([r["mode"] for r in cells])
    arrived=np.array([r["arrivals"]==3 for r in cells])
    codes={f"code{s}":np.array([[r[f"code{s}_{k}"] or 0 for k in range(4)] for r in cells]) for s in range(3)}
    dist={k:squared(z) for k,z in (start|codes).items()}
    donors=[]
    for name,d in dist.items():
        for i,c in enumerate(cells):
            allowed=(blocks!=blocks[i])&(gaps==gaps[i])
            if name in codes:
                allowed&=arrived
                if not arrived[i]:
                    continue
            if not allowed.any():
                continue
            tied=allowed&(d[i]==d[i,allowed].min())
            donors.append(dict(scene=c["scene"],view=name,mode=c["mode"],gap=c["gap"],block=c["block"],
                 matches=float(np.mean(modes[tied]==modes[i])),donor=" ".join(np.array(ids)[tied])))
    table("donors.csv",donors)
    table("forecast-codes.csv",[dict(scene=c["scene"],seed=s,**{f"pred{k}":float(v) for k,v in enumerate(start[f"pred{s}"][i])},
            observed_rmse=float(np.sqrt(np.mean((codes[f"code{s}"][i]-start[f"pred{s}"][i])**2))) if arrived[i] else None)
            for i,c in enumerate(cells) for s in range(3)])
    records=[]
    cache={}
    for axis in POSE+HAND:
        valid=np.array([r[axis] is not None for r in cells])
        if valid.tobytes() not in cache:
            cache[valid.tobytes()]=operators(dist,valid,blocks,gaps,np.ones(len(cells),bool))
        op,supported=cache[valid.tobytes()]
        err=errors(op,supported,np.array([r[axis] or 0 for r in cells]))
        for gap in GAPS:
            ix=supported&(gaps==gap)
            for key in dist:
                records.append(dict(metric=axis,gap=gap,view=key,**summarize_gain(err["mean"],err[key+"_1"],blocks,ix)))
            for s in range(3):
                records.append(dict(metric=axis,gap=gap,view=f"residual{s}",
                    **summarize_gain(err[f"resid{s}_1_mean"],err[f"resid{s}_1_start"],blocks,ix)))
    table("retrieval.csv",records)
    return records


def main():
    m=checked()
    verify(ROOT,read(OUT/"measured.json")["files"])
    verify(OUT,read(OUT/"issued.sha256.json"))
    with (REPORT/"attempts.csv").open() as f:
        rows=list(csv.DictReader(f))
    require([r["trial"] for r in rows]==[a["trial"] for b in m["blocks"] for a in b["trials"]],"Membership")
    cells=[cell([r for r in rows if r["scene"]==sid]) for sid in read(OUT/"issued.json")["ids"]]
    table("starts.csv",cells)
    matched={(int(c["block"]),int(c["gap"]),c["mode"]):c for c in cells}
    pairs=[]
    for k in range(1,5):
        for gap in GAPS:
            for mode in CONTRASTS:
                pairs.append(contrast(mode,matched[k,gap,"center"],matched[k,gap,mode],matched[k,gap,"color"]))
    table("contrasts.csv",pairs)
    longitudinal=[]
    for k in range(1,5):
        for mode in MODES:
            a,b=[matched[k,g,mode] for g in GAPS]
            longitudinal.append(dict(block=k,mode=mode,**{p:b[p]-a[p] if a["usable"] and b["usable"] else None for p in POSE}))
    table("gap-effects.csv",longitudinal)
    totals=[dict(gap=g,mode=v,arrived=sum(matched[k,g,v]["arrivals"] for k in range(1,5)),
                 usable_starts=sum(matched[k,g,v]["usable"] for k in range(1,5))) for g in GAPS for v in MODES]
    arrivals=sum(r["arrived"] for r in totals)
    transport=arrivals>=92 and all(r["arrived"]>=11 for r in totals)
    scores=retrieve(cells)
    findings={}
    for mode,(metric,_) in CONTRASTS.items():
        ph=physical([x for x in pairs if x["mode"]==mode])
        def pass_view(name):
            r=[v for v in scores if v["metric"]==metric and v["view"]==name]
            return len(r)==2 and all(x["passed"] for x in r)
        extra=[s for s in range(3) if pass_view(f"residual{s}")]
        findings[mode]=dict(physical=ph,forecast=pass_view("start"),residual_seeds=extra,
                            qualified=transport and ph["passed"] and pass_view("start") and len(extra)>=2)
    summary=dict(attempts=len(rows),arrivals=arrivals,transport=transport,cells=totals,contrasts=findings,
                 advance=any(x["qualified"] for x in findings.values()))
    store(REPORT/"summary.json",summary)
    print(summary)


if __name__=="__main__":
    main()
