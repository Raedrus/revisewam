"""Direct verification of decision gates and pickup targets from individual records."""
import csv
import numpy as np
from training.revision_sliding.audit import no_files
from .protocol import OUT,REPORT,GAPS,CMD,ROOT,verify,read,checked,require
from .integrity import store,start_packet
from .motor import original
from .measure import table


def rows(name):
    with (REPORT/name).open() as f:
        return list(csv.DictReader(f))


def localization(m):
    mot=original()
    results=[]
    for block in m["blocks"]:
        xyz={}
        for a in block["starts"]:
            images,q=start_packet(a)
            with no_files():
                x,d=mot.table_tab_pose(*images,q)
            xyz[a["scene"]]=(x,d)
        for gap in GAPS:
            by={}
            for j in block["trials"]:
                if j["gap"]!=gap:
                    continue
                rec=read(OUT/"trials"/j["trial"]/"record.json")["motor"]
                x,d=xyz[j["source"]]
                require(np.array_equal(x,rec["xyz"]) and np.array_equal(d,rec["axis"]),"Wrong localization source")
                by.setdefault((j["mode"],j["donor"]),[]).append(np.r_[1000*x[:2]+CMD*d/np.linalg.norm(d),d])
            for v in by.values():
                require(len(v)==3 and np.ptp(v,axis=0).max()==0,"Localization changed")
            def check(label,left,right):
                a,b=by[left][0],by[right][0]
                angle=np.arctan2(b[3],b[2])-np.arctan2(a[3],a[2])
                results.append(dict(block=block["index"]+1,gap=gap,comparison=label,
                    pickup_xy_mm=float(np.linalg.norm(b[:2]-a[:2])),heading_deg=np.rad2deg(angle)))
                if label.startswith("shared"):
                    require(np.array_equal(a,b),"Different pickup pose")
            for src in ("center","color"):
                check("shared_"+src,("center",src),("color",src))
            check("own",("center","center"),("color","color"))
            for v in ("flat1","flat2","flat3"):
                check(v,(v,v),("raised","raised"))
    table("localization.csv",results)
    return sum(r["comparison"].startswith("shared") for r in results)


def physical():
    attempts=rows("attempts.csv")
    count=0
    for c in rows("contrasts.csv"):
        data=[r for r in attempts if (r["gap"],r["block"])==(c["gap"],c["block"])]
        def v(mode,axis="pitch_deg",src=None):
            t=[r for r in data if r["mode"]==mode and r["donor"]==(src or mode)]
            require(len(t)==3 and all(x[k]=="True" for x in t for k in ("valid","lift_valid","strict_valid")),"Incomplete triple")
            return np.array([float(x[axis]) for x in t])
        def delta(axis):
            return np.median(v("raised",axis))-np.median(v(c["level"],axis))
        noise=max(abs(np.median(v("color",src=s))-np.median(v("center",src=s))) for s in ("center","color"))
        shift=delta("pitch_deg")
        sign=np.sign(shift)
        hot,cold=sign*v("raised"),sign*v(c["level"])
        ok=(noise<.6 and min(hot)>max(cold) and abs(shift)>max(2*noise,np.ptp(hot),np.ptp(cold))
            and abs(delta("depth_mm"))<=.5 and abs(delta("longitudinal_mm"))<=2
            and min(sign*delta(a) for a in ("pitch_deg","lift_pitch_deg","strict_pitch_deg"))>=.6)
        require((c["passes"]=="True")==ok and int(c["direction"])==(sign if ok else 0)
                and float(c["worst"])==noise,"Decision mismatch")
        count+=1
    return count


def classification():
    data=rows("starts.csv")
    with np.load(OUT/"start-features.npz") as z:
        feats={name:z[name].astype(float) for name in z.files}
    for s in range(3):
        feats[f"code{s}"]=np.array([[float(r[f"code{s}_{j}"]) for j in range(4)] for r in data])
    counts=0
    for r in rows("condition.csv"):
        bank=feats[r["view"]]
        ids=[i for i,x in enumerate(data) if x["gap"]==r["gap"] and x["mode"] in ("flat2","raised")]
        for kind in ("flat2","raised"):
            score=0
            for i in ids:
                if data[i]["mode"]!=kind:
                    continue
                candidates=[j for j in ids if data[j]["block"]!=data[i]["block"]]
                d=np.linalg.norm(bank[candidates]-bank[i],axis=1)
                score+=np.mean([data[j]["mode"]==kind for j,a in zip(candidates,d) if a==min(d)])
            require(score==float(r[kind]),"Condition retrieval mismatch")
            counts+=1
    return counts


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
    report=dict(shared_pairs=localization(m),contrasts=physical(),reader_checks=classification(),
                retrieval=verify_retrieval())
    store(REPORT/"independent.json",report)
    print(report)


if __name__=="__main__":
    main()
