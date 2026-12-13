"""Diagnostic context only. Quantify physical scale and nearest-neighbor composition."""
import csv
import numpy as np
from .analysis import extract
from .common import (N,OUT,ROOT,REPORT,read,verify,table,store,require)


def main():
    verify(ROOT,read(OUT/"retrieval.json"))
    with (REPORT/"measurements.csv").open() as f:
        rows=list(csv.DictReader(f))
    distances,y=extract(rows)
    session,cell,stop=[np.array([r[k] for r in rows]) for k in ("session","cell","stop")]
    valid=np.array([r["valid"]=="True" for r in rows])
    result=[]
    correlations=[]
    neighbors=[]
    for split,sub in (("train",np.arange(180)<N),("development",np.arange(180)>=N)):
        ix=sub&valid
        # A pooled correlation can reflect between-setting shifts rather than the finer detail.
        group=np.char.add(cell[ix],stop[ix])
        def centered(k):
            v=np.array([float(r[k]) for r,use in zip(rows,ix,strict=True) if use])
            return v-np.array([v[group==j].mean() for j in group])
        for a,b in (("pitch_deg","depth_mm"),("pitch_deg","lift_pitch_deg"),("yaw_deg","lift_yaw_deg"),
                    ("roll_deg","lift_roll_deg"),("yaw_deg","skew_px")):
            correlations.append(dict(split=split,n=int(ix.sum()),x=a,y=b,
                    within_stop_r=np.corrcoef(centered(a),centered(b))[0,1]))
        for k,length in (("yaw_deg",45),("pitch_deg",45),("roll_deg",12)):
            # Illustrative lever arm only, with the tab center fixed.
            effect=length*np.sin(np.deg2rad(y[k][ix]))
            result.append(dict(split=split,measure=k,n=int(ix.sum()),lever_mm=length,
                abs_p50_mm=np.median(abs(effect)),abs_p90_mm=np.percentile(abs(effect),90),
                depth_corr=np.corrcoef(y[k][ix],y["depth_mm"][ix])[0,1]))
        for name,d in distances.items():
            for i in np.flatnonzero(sub):
                eligible=(session!=session[i])&(cell==cell[i])&(np.arange(180)<N)
                tied=eligible&(d[i]==d[i,eligible].min())
                require(tied.sum()>0,"No eligible reference")
                neighbors.append(dict(split=split,trial=rows[i]["trial"],view=name,
                    donor=" ".join(rows[z]["trial"] for z in np.flatnonzero(tied)),
                    same_stop=float((stop[tied]==stop[i]).mean())))
    table("within-stop.csv",correlations)
    table("mechanical-scale.csv",result)
    table("neighbor-identity.csv",neighbors)
    stop_share={s:{k:np.mean([r["same_stop"] for r in neighbors if r["split"]==s and r["view"]==k])
                   for k in distances} for s in ("train","development")}
    store(REPORT/"neighbor-summary.json",stop_share)
    print(stop_share)


if __name__=="__main__":
    main()
