"""Audit timestamps, roles, calibration targets and nearest-neighbor decisions after the score seal."""
import hashlib,math
from collections import Counter
import numpy as np
import torch
from training.revision_adaptation.rank import load_locked
from training.revision_adaptation.adapters import dino,fingerprint
from training.revision_adaptation.guard import no_files
from training.revision_adaptation.splits import paired,disjoint,token
from .protocol import (CAL,OUT,ROOT,FIT,PREVIOUS,PARENT,POOL,EXPERTS,HERE,REPORT,RUN,REGIMES,
                       checked,read,verify,digest,require,split,schedule)
from .boundary import sensor_packet
from .sensors import store,table


def physical(spec,folder):
    errors=[]
    for j in spec["scenes"]:
        sid=j["scene_id"]
        for mode in ("capture","execute"):
            parts=read(folder/"audit/support"/f"{mode}-{sid}.json")
            names=set() if j["stop_gap_mm"] is None else {"stop"}
            if j["support"]=="flat2":
                names.update(["support","rear"])
            require(names==set(parts),"Support disagreement")
            xyz=np.array([.468,-.105])+np.array(j["reset_jitter"][:2])*.001
            ang=math.radians(j["reset_jitter"][2])
            axis=np.array([math.cos(ang),math.sin(ang)])
            for name,item in parts.items():
                dx={"stop":-(55+j["stop_gap_mm"]),"support":32,"rear":-32}[name]
                expected=np.r_[xyz+dx*.001*axis,.006 if name=="stop" else .0005]
                err=float(np.max(abs(expected-item["xyz"])))
                require(err<1e-6 and np.max(abs(axis-item["axis"][:2]))<1e-4,"Support pose")
                errors.append(err)
    return max(errors)


def roles(test,cal):
    require((cal,test)==(schedule(True),schedule(False)),"Changed draw order")
    split(cal,test)
    old=read(PARENT/"manifest.json")
    previous=read(PREVIOUS/"evaluation-plan.json")
    p=read(PREVIOUS/"practice-plan.json")
    locations={"archive":[POOL/"trials"/j["id"] for j in read(PREVIOUS/"archive.json")],
        "practice":[PREVIOUS/"practice/starts"/b["starts"][0]["scene"] for b in p["blocks"]]}
    trips={"archive":[x.name for x in locations["archive"]],
           "practice":[j["trial"] for block in p["blocks"] for j in block["trials"]]}
    groups={}
    for name,folder,m in (("qualification",PARENT,old),("retired",PREVIOUS/"evaluation",previous),
                         ("calibration",CAL,cal),("evaluation",OUT,test)):
        locations[name]=[folder/"starts"/x["scene_id"] for x in m["scenes"]]
        trips[name]=[j["trial"] for x in m["scenes"] for j in x["jobs"]]
        groups[name]=[x["group"] for x in m["scenes"]]
        if folder in (CAL,OUT):
            require(set(locations[name])==set((folder/"starts").iterdir()) and
                    set(trips[name])=={x.name for x in (folder/"trials").iterdir()},"Unknown attempt")
    packets={k:[paired(d) for d in v] for k,v in locations.items()}
    for streams in (locations,trips,groups,packets):
        disjoint({k:[x.name if hasattr(x,"name") else x for x in v] for k,v in streams.items()})
    return {name:dict(starts=len(v),trials=len(trips[name]),pairs_sha=token(v),
             unique_pairs=len(set(v)),trials_sha=token(trips[name])) for name,v in packets.items()}


def chronology():
    def window(folder,phase,n):
        jobs=[read(p) for p in (folder/"logs").glob(phase+"*.json")]
        require(len(jobs)==n and sorted(x["index"] for x in jobs if x["code"]==0)==list(range(n)),"Sessions")
        return min(x["start"] for x in jobs),max(x["end"] for x in jobs)
    ns=lambda p:p.stat().st_mtime_ns
    times=dict(design=ns(REPORT/"design.sha256"),retired_check=ns(REPORT/"retired-audit.json"),
               precommit=ns(RUN/"precommit.json"))
    for folder,n,role in ((CAL,12,"calibration"),(OUT,56,"test")):
        times[role+"_capture"],times[role+"_captured"]=window(folder,"capture",n)
        if folder==CAL:
            times["calibration_seal"]=ns(CAL/"issued.json")
        else:
            times["issued"]=read(OUT/"decisions.json")["issued"]
            times["replayed"]=read(OUT/"readback.json")["verified_ns"]
        times[role+"_movement"],times[role+"_done"]=window(folder,"execute",n)
        if folder==CAL:
            times["table"]=ns(RUN/"selector.npz")
            times["lock"]=ns(RUN/"lock.json")
    times["hands"]=ns(OUT/"substitutions.json")
    times["sealed"]=ns(OUT/"measurements.json")
    times["boundary"]=ns(REPORT/"boundary.json")
    times["graded"]=ns(OUT/"evaluated.json")
    ordered=[v for k,v in times.items() if k!="test_done"]
    require(sorted(ordered)==ordered and times["test_done"]<times["graded"] and
            max(read(p)["end_ns"] for p in (OUT/"audit/instrumentation").glob("*/trace.json"))<=times["hands"],
            "Chronology mismatch")
    require(read(RUN/"analysis.json")["created_ns"]<times["test_capture"],"Analysis after capture")
    return times


@torch.no_grad()
def independently(test,cal):
    panel,net,banks=load_locked()
    start=fingerprint(panel,net)
    def key(d):
        x=sensor_packet(d)
        with no_files():
            return dino(net,x.ws_pickup,x.wr_start)
    queries=np.stack([key(CAL/"starts"/x["scene_id"]) for x in cal["scenes"]])
    records=read(CAL/"diagnostics.json")
    errors=np.array([[[sum((a-b)**2 for a,b in zip(x["predicted"][s][method],x["observed"][s]))/3.
                       for method in EXPERTS] for s in ("0","1","2")] for x in records])
    archive=np.vstack([bank["keys"][:24] for (s,c),bank in banks.items() if s==0])
    new=banks[0,12]["keys"][24:]
    distance=lambda q,z:np.array([np.sum(np.square(q-row)) for row in z])
    radius=float(max(min(distance(q,new)) for q in queries))
    with np.load(RUN/"selector.npz",allow_pickle=False) as z:
        require(np.array_equal(queries,z["keys"]) and np.allclose(errors,z["errors"],rtol=0,atol=1e-15)
                and radius==float(z["radius"]),"Reliability calibration")
    issue=read(OUT/"decisions.json")["scenes"]
    observations=[]
    for j in test["scenes"]:
        sid=j["scene_id"]
        entry=issue[sid]
        q=key(OUT/"starts"/sid)
        require(hashlib.sha256(q.tobytes()).hexdigest()==entry["feature_sha256"],"Detached key drift")
        dnew=float(min(distance(q,new)))
        dold=float(min(distance(q,archive)))
        accept=dnew<=radius and dnew<dold
        routing=entry["routing"]
        require(routing["practice"]==dnew and routing["archive"]==dold and accept==routing["accepted"],
                "Support mismatch")
        distances=distance(q,queries)
        cut=np.sort(distances)[2]
        inner=distances<cut
        ties=distances==cut
        loss=(errors[inner].sum(0)+errors[ties].mean(0)*(3-inner.sum()))/3.
        picks=[]
        for s in range(3):
            rec=routing["seeds"][str(s)]
            expected=EXPERTS[int(loss[s].argmin())] if accept else "v3"
            require(np.allclose(loss[s],rec["loss"],atol=1e-15,rtol=1e-15)
                    and rec["routes"]["selector"]==expected,"Local reliability decision")
            picks.append(expected)
        observations.append(dict(scene=sid,regime=j["regime"],draw=j["block"]+1,
             dnew=dnew,dold=dold,accepted=accept,threshold=radius,third_ties=int(ties.sum()),
             s0=picks[0],s1=picks[1],s2=picks[2]))
    require(start==fingerprint(panel,net),"Endpoint drift")
    table("support.csv",observations)
    result={}
    for r in REGIMES:
        subset=[x for x in observations if x["regime"]==r]
        result[r]=dict(count=len(subset),accepted=sum(x["accepted"] for x in subset),
          interval=[min(x["dnew"] for x in subset),max(x["dnew"] for x in subset)],
          sources=[dict(Counter(x[k] for x in subset)) for k in ("s0","s1","s2")])
    return dict(radius=radius,support=result,global_proxy_mse=errors.mean(axis=0).tolist())


def main():
    test=checked()
    verify(ROOT,read(RUN/"analysis.json")["sources"])
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    cal=read(RUN/"calibration.json")
    validation=dict(roles=roles(test,cal),times=chronology(),cross_role_overlap=0,exact=True,
       max_static_error_m=max(physical(test,OUT),physical(cal,CAL)),**independently(test,cal))
    store(REPORT/"verification.json",validation)
    print("Split, timing, support and local selection checks passed")


if __name__=="__main__":
    main()
