"""Custodian audit only. Rebuild lineage, shared reset blocks and information cutoffs."""
import hashlib,json,math
from collections import Counter
from itertools import combinations
import numpy as np
from .protocol import (ROOT,OUT,HERE,REPORT,RUN,PARENT,POOL,PRACTICE,FIT,COMMANDS,
                       checked,read,require,verify,digest,archive_ids,schedules)
from .sensors import store
from training.world_model.dataset import _load_rgb,PICKUP_WS_CROP_FRAC,WRIST_START_CROP_FRAC


def token(items):
    return hashlib.sha256(json.dumps(items,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def paired(folder):
    a=_load_rgb(folder/"start-workspace.png",PICKUP_WS_CROP_FRAC)
    b=_load_rgb(folder/"start-wrist.png",WRIST_START_CROP_FRAC)
    return hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest()


def disjoint(groups):
    for a,b in combinations(groups,2):
        require(not set(groups[a]).intersection(groups[b]),"Role collision "+a+" and "+b)


def chronology():
    def window(directory,phase,n):
        logs=[read(p) for p in (directory/"logs").glob(phase+"*.json")]
        require(sorted(x["index"] for x in logs if x["code"]==0)==list(range(n)) and len(logs)==n,
                "Missing, repeated or failed session")
        return min(x["start"] for x in logs),max(x["end"] for x in logs)
    times=dict(precommit=(RUN/"precommit.json").stat().st_mtime_ns)
    for role,folder,n in (("practice",PRACTICE,6),("evaluation",OUT,48)):
        times[role+"_capture_begin"],times[role+"_capture_end"]=window(folder,"capture",n)
        if role=="evaluation":
            decisions=read(OUT/"decisions.json")
            require(decisions["lock"]==digest(FIT/"lock.json"),"Changed model lock")
            times["issued"]=decisions["issued"]
            times["ranking_replayed"]=read(OUT/"readback.json")["verified_ns"]
        else:
            times["practice_seal"]=(PRACTICE/"issued.sha256.json").stat().st_mtime_ns
        times[role+"_begin"],times[role+"_end"]=window(folder,"execute",n)
        if role=="practice":
            times["export"]=(FIT/"input.json").stat().st_mtime_ns
            times["fitted"]=read(FIT/"fits.json")["completed_ns"]
            times["lock"]=(FIT/"lock.json").stat().st_mtime_ns
    # A sensor follower can finish just before the final worker exits.
    times["hands"]=(OUT/"substitutions.json").stat().st_mtime_ns
    times["sensor_seal"]=(OUT/"measurements.json").stat().st_mtime_ns
    times["readback"]=(REPORT/"boundary.json").stat().st_mtime_ns
    times["graded"]=(OUT/"evaluated.json").stat().st_mtime_ns
    ordered=[v for k,v in times.items() if k!="evaluation_end"]
    require(ordered==sorted(ordered) and times["evaluation_begin"]<times["evaluation_end"]<times["graded"],
            "Invalid timing")
    last=max(read(p)["end_ns"] for p in (OUT/"audit/instrumentation").glob("*/trace.json"))
    require(last<=times["hands"],"Hand replay before last command")
    return times


def physical(spec):
    errors=[]
    for j in spec["scenes"]:
        sid=j["scene_id"]
        for mode in ("capture","execute"):
            parts=read(OUT/"audit/support"/f"{mode}-{sid}.json")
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


def main():
    spec=checked()
    practice=read(RUN/"practice-plan.json")
    require((practice,spec)==schedules(),"Schedule drift")
    parent=read(PARENT/"manifest.json")
    roles=read(PARENT/"roles.json")
    archive=archive_ids()
    require(archive==read(RUN/"archive.json"),"Archive drift")
    verify(ROOT,read(PRACTICE/"verification.json")["files"])
    verify(FIT,read(FIT/"input.json"))
    verify(OUT,read(OUT/"decisions.sha256.json"))
    verify(ROOT,read(OUT/"evaluated.json"))
    ids=dict(archive=[a["id"] for a in archive],
             qualification=[x["trial"] for j in parent["scenes"] for x in j["jobs"]],
             adaptation=[x["trial"] for b in practice["blocks"] for x in b["trials"]],
             evaluation=[x["trial"] for j in spec["scenes"] for x in j["jobs"]])
    disjoint(ids)
    groups={read(POOL/"trials"/t/"record.json")["session_group"] for t in ids["archive"]}
    disjoint(dict(archive=groups,qualification=[x["group"] for x in parent["scenes"]],
                  adaptation=[b["starts"][0]["scene"] for b in practice["blocks"]],
                  evaluation=[x["group"] for x in spec["scenes"]]))
    for name,root in (("adaptation",PRACTICE),("evaluation",OUT)):
        require(set(ids[name])=={p.name for p in (root/"trials").iterdir()},"Unexpected trials")
    require(not any((PRACTICE/d).exists() for d in ("scoring","audit/trials","evaluation")),"Scored practice")
    sources=read(PRACTICE/"verification.json")["ids"]
    for c in COMMANDS:
        expected=[x["id"] for x in archive if x["command"]==c]+[
            j["trial"] for b in practice["blocks"] for j in b["trials"] if j["command"]==c]
        require(sources[str(c)]==expected and len(expected)==42,"Unexpected fit row")
    folders=dict(archive=[POOL/"trials"/t for t in ids["archive"]],
                 qualification=[PARENT/"starts"/j["scene_id"] for j in parent["scenes"]],
                 adaptation=[PRACTICE/"starts"/b["starts"][0]["scene"] for b in practice["blocks"]],
                 evaluation=[OUT/"starts"/j["scene_id"] for j in spec["scenes"]])
    packets={k:[paired(p) for p in paths] for k,paths in folders.items()}
    disjoint(packets)
    for name,root in (("adaptation",PRACTICE),("evaluation",OUT)):
        require(set(folders[name])==set((root/"starts").iterdir()),"Unknown start")
    require(len(set(tuple(d) for r in roles.values() for d in r["draws"]))==20,"Draw overlap")
    result=dict(overlap=0,role_sha256=digest(PARENT/"roles.json"),practice_placements=0,
        times_ns=chronology(),archive_groups=len(groups),max_static_error_m=physical(spec),
        roles={r:dict(draws=len(roles[r]["draws"]) if r in roles else None,
            draw_hash=token(roles[r]["draws"]) if r in roles else None,
            trials=len(ids[r]),trials_sha256=token(ids[r]),packets=len(packets[r]),
            paired_crops_sha256=token(packets[r]),unique_pairs=len(set(packets[r]))) for r in folders})
    store(REPORT/"roles-audit.json",result)
    print("Verified role membership, no trial, draw or paired pickup crop overlap, and lock chronology")


if __name__=="__main__":
    main()
