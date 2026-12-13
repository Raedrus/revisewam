"""Direct readback of the main decisions and post-hoc localization checks."""
import csv
import numpy as np
from training.revision_sliding.audit import no_files
from .protocol import ROOT,OUT,REPORT,checked,read,verify,require,MODES,GAPS,CMD
from .integrity import start_packet,store
from .motor import original
from .measure import table


def rows(name):
    with (REPORT/name).open() as f:
        return list(csv.DictReader(f))


def sensor_readback(m):
    mot=original()
    a=rows("attempts.csv")
    starts=rows("starts.csv")
    diffs=[]
    for b in m["blocks"]:
        for gap in GAPS:
            items={j["mode"]:j for j in b["starts"] if j["gap"]==gap}
            locs={}
            for mode,j in items.items():
                views,q=start_packet(j)
                with no_files():
                    tab,axis=mot.table_tab_pose(*views,q)
                locs[mode]=(q,tab,axis,1000*tab[:2]+CMD*axis/np.linalg.norm(axis))
            ctrl=locs["center"]
            for mode in MODES[1:]:
                obs=locs[mode]
                require(np.array_equal(ctrl[0],obs[0]),"Unmatched joints")
                def median(v,key):
                    return float(np.median([float(r[key]) for r in a if r["scene"]==items[v]["scene"]]))
                def delta(key):
                    return median(mode,key)-median("center",key)
                def first(v):
                    return next(r for r in starts if r["scene"]==items[v]["scene"])
                row=dict(block=b["index"]+1,gap=gap,mode=mode,
                     tab_xy_delta_mm=np.linalg.norm(obs[1][:2]-ctrl[1][:2])*1000,
                     pickup_target_delta_mm=np.linalg.norm(obs[3]-ctrl[3]),
                     heading_delta_deg=np.rad2deg(np.arctan2(*obs[2][::-1])-np.arctan2(*ctrl[2][::-1])))
                for key in ("lift_pitch_deg","pitch_deg","strict_pitch_deg","depth_mm","longitudinal_mm",
                            "gap_mm","yaw_deg","area_frac","height_px","correction_mm","skew_px"):
                    row[key]=delta(key)
                for seed in range(3):
                    row[f"code_distance_{seed}"]=np.linalg.norm([float(first(mode)[f"code{seed}_{i}"])-
                           float(first("center")[f"code{seed}_{i}"]) for i in range(4)])
                diffs.append(row)
    table("sensor-deltas.csv",diffs)
    return diffs


def verify_gate(m,axis,mode,minimum):
    a=rows("attempts.csv")
    out=[]
    for gap in GAPS:
        for i in range(1,5):
            def series(v,k):
                values=[float(x[k]) for x in a if int(x["block"])==i and int(x["gap"])==gap and x["mode"]==v]
                require(len(values)==3,"Missing triple")
                return np.array(values)
            def shift(v,k):
                return np.median(series(v,k))-np.median(series("center",k))
            x=series(mode,axis)
            y=series("center",axis)
            ctl=shift("color",axis)
            change=shift(mode,axis)
            sign=np.sign(change)
            ok=(min(x*sign)>max(y*sign) and abs(change)>max(np.ptp(x),np.ptp(y),2*abs(ctl))
                and abs(shift(mode,"longitudinal_mm"))<=2 and
                all(sign*shift(mode,k)>=minimum for k in ("lift_"+axis,axis,"strict_"+axis)))
            prior=next(t for t in rows("contrasts.csv") if int(t["gap"])==gap and int(t["block"])==i and t["mode"]==mode)
            require((prior["passes"]=="True")==bool(ok) and
                    (prior["nuisance_ok"]=="True")==bool(abs(ctl)<minimum),"Gate disagreement")
            out.append(int(ok))
    return sum(out)


def verify_retrieval():
    # Direct loops independently reconstruct both retrieval levels from start and arrival.
    data=rows("starts.csv")
    measured=rows("retrieval.csv")
    with np.load(OUT/"start-features.npz") as z:
        x=z["start"].astype(float)
    codes=np.array([[[float(r[f"code{s}_{i}"]) for i in range(4)] for r in data] for s in range(3)])
    residuals=[]
    for gap in GAPS:
        ids=[i for i,r in enumerate(data) if int(r["gap"])==gap]
        for axis in ("pitch_deg","yaw_deg"):
            y=np.array([float(r[axis]) for r in data])
            for seed in (-1,0,1,2):
                view="start" if seed==-1 else f"residual{seed}"
                err=[]
                for i in ids:
                    donor=[j for j in ids if data[j]["block"]!=data[i]["block"]]
                    def target(k):
                        if seed<0:
                            return y[k]
                        sub=[j for j in donor if data[j]["block"]!=data[k]["block"]]
                        nearest=min(sub,key=lambda j:np.linalg.norm(codes[seed,k]-codes[seed,j]))
                        return y[k]-y[nearest]
                    neighbor=min(donor,key=lambda j:np.linalg.norm(x[j]-x[i]))
                    err.append([abs(target(i)-target(neighbor)),abs(target(i)-np.mean([target(j) for j in donor]))])
                r=next(r for r in measured if r["view"]==view and int(r["gap"])==gap and r["metric"]==axis)
                residuals.extend(abs(np.mean(err,0)-[float(r["mae"]),float(r["reference"])]))
    require(max(residuals)<1e-6,"Retrieval check")
    return dict(count=len(residuals),maximum=max(residuals))


def main():
    m=checked()
    verify(ROOT,read(OUT/"measured.json")["files"])
    verify(OUT,read(OUT/"issued.sha256.json"))
    require(all(r["usable"]=="1" for r in rows("starts.csv")),"This readback requires complete sets")
    diffs=sensor_readback(m)
    report=dict(contrast_matches=dict(raised=verify_gate(m,"pitch_deg","raised",.6),
                                      offset=verify_gate(m,"yaw_deg","offset",.3)),
                retrieval=verify_retrieval(),nuisance_above_at_lift=sum(abs(x["lift_pitch_deg"])>=.6
                    for x in diffs if x["mode"]=="color"))
    store(REPORT/"independent.json",report)
    print(report)
    for mode in MODES[1:]:
        subset=[x for x in diffs if x["mode"]==mode]
        for k in ("pickup_target_delta_mm","heading_delta_deg","lift_pitch_deg","pitch_deg","strict_pitch_deg",
                  "depth_mm","longitudinal_mm","yaw_deg","gap_mm","code_distance_0","code_distance_1","code_distance_2"):
            a=np.array([r[k] for r in subset])
            print(mode,k,"min median max",np.round(np.percentile(a,[0,50,100]),4),"abs median",round(np.median(abs(a)),4))


if __name__=="__main__":
    main()
