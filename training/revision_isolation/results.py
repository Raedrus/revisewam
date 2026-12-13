"""Grade the fixed physical contrasts separately from reader and forecast retrieval."""
import csv
import numpy as np
from training.revision_pool_a2.results import cell,HAND,POSE,physical
from training.revision_pool_a_audit.neighbors import operators,errors,squared,gain
from .protocol import checked,OUT,ROOT,REPORT,MODES,GAPS,read,verify,require
from .measure import table,store


def finish(cells):
    # First index is the physical finish, second is the localization frame.
    a,b,c,d=[cells[x,y] for x in ("center","color") for y in ("center","color")]
    def delta(x,y):
        return y["pitch_deg"]-x["pitch_deg"] if x["usable"] and y["usable"] else None
    green,blue=delta(a,c),delta(b,d)
    worst=max(abs(green),abs(blue)) if None not in (green,blue) else None
    return dict(block=a["block"],gap=a["gap"],shared_green=green,shared_blue=blue,
                own=delta(a,d),switch_green=delta(a,b),switch_blue=delta(c,d),
                worst=worst,quiet=worst is not None and worst<.6)


def compare(base,test,control):
    out=dict(block=base["block"],gap=base["gap"],level=base["mode"],
             nuisance_ok=control["quiet"],worst=control["worst"],direction=0,passes=False,
             depth_ok=False,angle_ok=False)
    if not (base["usable"] and test["usable"]):
        return out
    for k in (*POSE,"lift_pitch_deg","strict_pitch_deg","lift_depth_mm","strict_depth_mm",*HAND):
        out[k]=test[k]-base[k] if None not in (test[k],base[k]) else None
    p=out["pitch_deg"]
    sign=int(np.sign(p))
    high,low=(test,base) if sign>0 else (base,test)
    sep=high["pitch_deg_min"]-low["pitch_deg_max"]
    spread=max(test["pitch_deg_range"],base["pitch_deg_range"])
    angle=min(sign*x for x in (p,out["lift_pitch_deg"],out["strict_pitch_deg"]))>=.6
    depth=abs(out["depth_mm"])<=.50
    ok=bool(angle and depth and sep>0 and abs(out["longitudinal_mm"])<=2 and
            control["quiet"] and abs(p)>max(spread,2*control["worst"]))
    return out|dict(angle_ok=angle,depth_ok=depth,separation=sep,spread=spread,
                    passes=ok,direction=sign if ok else 0)


def classify(dist,cells):
    records=[]
    for gap in GAPS:
        ix=[i for i,x in enumerate(cells) if int(x["gap"])==gap and x["mode"] in ("raised","flat2")]
        require(len(ix)==8,"Primary pairs")
        for name,mat in dist.items():
            scores={"raised":[],"flat2":[]}
            for i in ix:
                donors=[j for j in ix if cells[j]["block"]!=cells[i]["block"]]
                require(len(donors)==6,"Donor count")
                if name.startswith("code") and any(cells[j]["arrivals"]<3 for j in [i,*donors]):
                    continue
                d=mat[i,donors]
                ties=np.array(donors)[d==d.min()]
                mode=cells[i]["mode"]
                scores[mode].append(float(np.mean([mode==cells[j]["mode"] for j in ties])))
            n=sum(map(len,scores.values()))
            counts={k:sum(v) for k,v in scores.items()}
            records.append(dict(gap=gap,view=name,n=n,**counts,
                correct=sum(counts.values()),passed=n==8 and min(counts.values())>=3))
    return records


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
                passed=n==24 and ratio is not None and ratio>=.1 and positive>=3)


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
    return records,classify(dist,cells)


def main():
    m=checked()
    verify(ROOT,read(OUT/"measured.json")["files"])
    verify(OUT,read(OUT/"issued.sha256.json"))
    with (REPORT/"attempts.csv").open() as f:
        rows=list(csv.DictReader(f))
    jobs=[a for b in m["blocks"] for a in b["trials"]]
    require(len(rows)==192 and all(all(str(v)==r[k] for k,v in j.items())
            for j,r in zip(jobs,rows,strict=True)),"Membership")
    arms={}
    for r in rows:
        arms.setdefault((int(r["block"]),int(r["gap"]),r["mode"],r["donor"]),[]).append(r)
    require(len(arms)==64,"Factorial cells")
    cells={k:cell(v)|dict(donor=k[-1],source=v[0]["source"]) for k,v in arms.items()}
    table("cells.csv",list(cells.values()))
    own={c["scene"]:c for c in cells.values() if c["scene"]==c["source"]}
    require(len(own)==48,"Missing own-frame cells")
    starts=[own[sid] for sid in read(OUT/"issued.json")["ids"]]
    table("starts.csv",starts)
    controls=[]
    pairs=[]
    for b in range(1,5):
        for g in GAPS:
            local={(v,d):x for (i,j,v,d),x in cells.items() if (i,j)==(b,g)}
            ctl=finish(local)
            controls.append(ctl)
            for level in ("flat1","flat2","flat3"):
                pairs.append(compare(local[level,level],local["raised","raised"],ctl))
    table("color.csv",controls)
    table("contrasts.csv",pairs)
    totals=[dict(gap=g,mode=v,donor=d,arrived=sum(cells[i,g,v,d]["arrivals"] for i in range(1,5)))
            for b,g,v,d in cells if b==1]
    arrivals=sum(x["arrived"] for x in totals)
    transport=arrivals>=183 and all(x["arrived"]>=11 for x in totals)
    ph=physical([r for r in pairs if r["level"]=="flat2"])
    scores,classes=retrieve(starts)
    table("condition.csv",classes)
    def passed(records,name):
        rs=[r for r in records if r["view"]==name and r.get("metric","pitch_deg")=="pitch_deg"]
        return len(rs)==2 and all(x["passed"] for x in rs)
    readers=[s for s in range(3) if passed(classes,f"code{s}")]
    extra=[s for s in range(3) if passed(scores,f"residual{s}")]
    forecast=passed(scores,"start")
    summary=dict(attempts=len(rows),arrivals=arrivals,transport=transport,cells=totals,
                 physical=ph,forecast=forecast,reader_seeds=readers,reader_screen=len(readers)>=2,
                 residual_seeds=extra,advance=transport and ph["passed"] and forecast and len(extra)>=2)
    store(REPORT/"summary.json",summary)
    print({k:v for k,v in summary.items() if k!="cells"})


if __name__=="__main__":
    main()
