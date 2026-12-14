"""Extend the decoded-start audit to include both incomplete action trials."""
from collections import Counter
import cv2
from .contracts import HERE,OUT,REPORT,load,digest,check
from .registry import scheduled
from .recovered_cache import evidence
from .cohorts import receipt,ownership,locked
from .integrity import overlaps,snapshot,start_hashes
from .quarantine import INCIDENT,INTERRUPTED
from .replay import camera
from .sensors import images


def intervention_index():
    d=evidence()
    records={r["slot"]:r["files"] for r in load(INCIDENT)["quarantined"]}
    items=[]
    for r in d["rows"]:
        slot=r["slot"]
        f=OUT/"slots"/slot
        if slot in INTERRUPTED:
            frames=[]
            for name in ("start-workspace.png","start-wrist.png"):
                check(records[slot][name]==digest(f/name),"Changed interrupted camera")
                frames.append(camera(f/name))
            v=images(*frames)
            h=dict(ws=digest(frames[0].tobytes()),wr=digest(frames[1].tobytes()),
                 pickup=digest(v[0].tobytes()),wrist=digest(v[1].tobytes()),
                 paired=digest(v[:2].tobytes()),nest=digest(v[3].tobytes()))
            seal=None
        else:
            h=start_hashes(f)
            seal=digest(f/"seal.json")
        items.append(dict(role=r["role"],slot=slot,group=r["group"],seal=seal,views=h))
    index=dict(program=digest(HERE/"incident_integrity.py"),incident=digest(INCIDENT),entries=items)
    receipt(OUT/"index/intervention-starts.json",index)
    return index


def run():
    cv2.setNumThreads(1)
    inputs={}
    entries=[]
    ancestry=scheduled()
    for k in ("legacy","acquisition","skill_controls","judge_transfer","archive","k0_choice"):
        snap=snapshot(k)
        check(snap["program"]==digest(HERE/"integrity.py"),"Index program")
        inputs[k]=digest(OUT/"index"/(k+".json"))
        entries.extend(snap["entries"])
        if k not in ("legacy","acquisition"):
            ancestry+=locked(k)["rows"]
    entries.extend(intervention_index()["entries"])
    inputs["interventions"]=digest(OUT/"index/intervention-starts.json")
    ancestry+=locked("interventions")["rows"]
    conflicts=overlaps(entries)
    counts={k:len(v) for k,v in conflicts.items()}
    result=dict(index=inputs,parents=len(ownership(ancestry)),attempts=len(ancestry),
             roles=dict(Counter(r["role"] for r in entries)),cross_role_counts=counts,collisions=conflicts,
             clean=not any(counts[k] for k in ("paired","ws","wr")),quarantined=sorted(INTERRUPTED))
    receipt(REPORT/"image-audit-k0_choice.json",result)
    print(counts,result["clean"])


if __name__=="__main__":
    run()
