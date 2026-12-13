"""Check role isolation using reset identities and the actual captured and executed populations."""
from collections import Counter
import math
import numpy as np
from .protocol import ROOT,OUT,HERE,REPORT,checked,read,require,verify,digest
from .sensors import store


def split_check(spec,roles):
    require(spec["split"]=="qualification" and set(roles)=={"qualification","adaptation","evaluation"},"Wrong roles")
    assignments={k:set(map(tuple,v["draws"])) for k,v in roles.items()}
    require(len(set.union(*assignments.values()))==sum(len(v["draws"]) for v in roles.values())==20,"Draw overlap")
    require({k for k,v in roles.items() if v["status"]=="active"}=={"qualification"},"Unexpected active split")
    for role in ("adaptation","evaluation"):
        require(roles[role]["status"]=="reserved","Role unlocked")
    scheduled=Counter(tuple(j["reset_jitter"]) for j in spec["scenes"])
    require(scheduled==Counter({d:6 for d in assignments["qualification"]}),"Wrong membership")
    for j in spec["scenes"]:
        require(j["reset_jitter"]==roles["qualification"]["draws"][j["block"]],"Mixed draw")


def main():
    m=checked()
    roles=read(OUT/"roles.json")
    split_check(m,roles)
    verify(OUT,read(OUT/"decisions.sha256.json"))
    ids={x["scene_id"] for x in m["scenes"]}
    require(ids=={p.name for p in (OUT/"starts").iterdir()}==set(read(OUT/"decisions.json")["scenes"]),"Start mismatch")
    require(not any((OUT/k).exists() for k in ("evaluation","adaptation")),"Reserved data")
    for name in ("collect","record","rank","decision","boundary"):
        f=HERE/(name+".py")
        require(digest(f)==digest(HERE.parent/"revision_attribution"/f.name),"Frozen module drift")
    errors=[]
    for j in m["scenes"]:
        sid=j["scene_id"]
        for mode in ("capture","execute"):
            parts=read(OUT/"audit/support"/f"{mode}-{sid}.json")
            names=set() if j["stop_gap_mm"] is None else {"stop"}
            if j["support"]=="flat2":
                names.update(["support","rear"])
            require(names==set(parts),"Support disagreement")
            if not names:
                continue
            xyz=np.array([.468,-.105])+np.array(j["reset_jitter"][:2])*.001
            ang=math.radians(j["reset_jitter"][2])
            axis=np.array([math.cos(ang),math.sin(ang)])
            for name,item in parts.items():
                dx={"stop":-(55+j["stop_gap_mm"]),"support":32,"rear":-32}[name]
                expected=np.r_[xyz+dx*.001*axis,.006 if name=="stop" else .0005]
                err=float(np.max(abs(expected-item["xyz"])))
                require(err<1e-6 and np.max(abs(axis-item["axis"][:2]))<1e-4,"Support pose")
                errors.append(err)
    trials={a["trial"] for j in m["scenes"] for a in j["jobs"]}
    require(trials=={p.name for p in (OUT/"trials").iterdir()} and len(trials)==324,"Trial mismatch")
    times=[read(p) for p in (OUT/"logs").glob("*.json")]
    require(max(r["end"] for r in times if r["phase"]=="capture")<read(OUT/"decisions.json")["issued"]
            <read(OUT/"readback.json")["verified_ns"]<min(r["start"] for r in times if r["phase"]=="execute"),
            "Seal order")
    require((OUT/"measurements.json").stat().st_mtime_ns<(REPORT/"boundary.json").stat().st_mtime_ns
            <(OUT/"evaluated.json").stat().st_mtime_ns,"Unsealed retrospective choices")
    result=dict(active="qualification",draw_counts={k:len(v["draws"]) for k,v in roles.items()},
                overlap=0,reserved_captures=0,reserved_motions=0,captures=len(ids),attempts=len(trials),
                max_static_error_m=max(errors),role_sha256=digest(OUT/"roles.json"))
    store(REPORT/"roles-audit.json",result)
    print(result)


if __name__=="__main__":
    main()
