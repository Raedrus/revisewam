"""Post hoc falsification of nuisance sensitivity on *closed controls*.

The only changes are in camera tensors for inference. No intervention records
are valid training data or evidence of a physical placement.
"""
from dataclasses import replace
from collections import Counter, defaultdict
import numpy as np
import torch
import cv2
from training.revision_v2.contracts import load,check,digest
from .contracts import OUT,REPORT,HERE,once
from .review_fit import Reviewer,CAL,FIT
from .review import encode,verdict
from .review_labels import inputs,STORE
from .reference import crops


def exchange(dst,src,top=True):
    """Only the upper or lower 80 rows of the 330-row overhead crop."""
    a=dst.settled_top.copy()
    box=np.s_[190:270,660:1080] if top else np.s_[440:520,660:1080]
    a[box]=src.settled_top[box]
    return replace(dst,settled_top=a)


def occupancy(p):
    roi=crops(p.settled_near,p.settled_top)[1]
    # Deliberately broad orange screen, no target identity, pose or segmentation buffer.
    m=cv2.inRange(cv2.cvtColor(roi,cv2.COLOR_RGB2HSV),(8,58,45),(20,255,255))
    return dict(upper=int(np.count_nonzero(m[:80])),lower=int(np.count_nonzero(m[-80:])),
                center=int(np.count_nonzero(m[80:-80])))


def analyze(source,other,reader,threshold):
    x,q=encode(source)
    upper=exchange(source,other)
    u,qu=encode(upper)
    lower=exchange(source,other,False)
    z,qz=encode(lower)
    check(np.array_equal(x[0],u[0]) and np.array_equal(x[1,0],u[1,0]),"Changed protected view")
    v,qv=encode(replace(source,settled_top=other.settled_top))
    n,qn=encode(replace(source,settled_near=other.settled_near))
    interventions=dict(original=(x,q),upper=(u,qu),upper_fixed_quality=(u,q),
               quality_only=(x,qu),lower=(z,qz),all_overhead=(v,qv),all_oblique=(n,qn))
    a,b=(torch.tensor(np.stack(v),device=reader.device) for v in zip(*interventions.values(),strict=True))
    res=reader.scores(a,b)
    results={}
    for (k,(_,quality)),p in zip(interventions.items(),res,strict=True):
        results[k]=dict(call=verdict(p,quality,threshold),seat=float(p[0]),quality=quality.tolist())
    return dict(occupancy=occupancy(source),alternate=occupancy(other),tests=results)


def summarize(rows):
    if not rows:
        return {}
    return {k:dict(n=len(rows),calls=dict(Counter(r["tests"][k]["call"] for r in rows)),
                  mean_seat=float(np.mean([r["tests"][k]["seat"] for r in rows])))
            for k in rows[0]["tests"]}


def main():
    cv2.setNumThreads(1)
    led=REPORT/"control-review.json"
    original=load(led)
    check(original["source"]==digest(REPORT/"controls.json"),"Control source drift")
    # Use the closed fit set only as a neutral, no-arm image source. Match
    # camera layout, never a physical outcome, action, or reviewer probability.
    data=STORE/"judge_fit/consensus.json"
    check(load(FIT)["training"]==digest(data),"Changed historical optical panel")
    assigned={x["slot"]:x for x in load(REPORT/"review-assignments.json")["rows"]}
    donors=defaultdict(list)
    for x in sorted(load(data)["rows"],key=lambda r:r["id"]):
        job=assigned[x["id"]]
        if x["consensus"]=="s" and job["gain"]==1:
            donors[job["layout"]].append(x)
    controls={r["slot"]:r for r in load(REPORT/"controls.json")["rows"]}
    reader=Reviewer()
    threshold=load(CAL)["threshold"]
    count=Counter()
    pairs=[]
    for row in original["rows"]:
        if row["crossed"] is not True or row["status"]!="withdrawn":
            continue
        sid=row["id"]
        setup=controls[sid]["layout"]
        donor=donors[setup][count[setup]%len(donors[setup])]
        count[setup]+=1
        live=inputs(row,OUT/"slots"/sid)
        still=inputs(donor)
        a=analyze(live,still,reader,threshold)
        b=analyze(still,live,reader,threshold)
        check(a["tests"]["original"]["call"]==row["call"] and
              abs(a["tests"]["original"]["seat"]-row["prob"][0])<1e-4,"Reviewer drift")
        pairs.append(dict(id=sid,arm=row["arm"],donor=donor["id"],live=a,staged=b))
    results={}
    for name in ("all",*sorted({x["arm"] for x in pairs})):
        rows=[x for x in pairs if name=="all" or x["arm"]==name]
        results[name]={k:summarize([r[k] for r in rows]) for k in ("live","staged")}
    once(REPORT/"review-intervention.json",dict(source=digest(led),fit=digest(data),code=digest(HERE/"review_intervention.py"),
         calibration=digest(CAL),rows=pairs,results=results,
         scope="Sensor sensitivity only. Artificial cross-view substitutions cannot validate an operational reviewer."))
    for k,v in results["selected"].items():
        print(k,{a:(t["calls"],round(t["mean_seat"],4)) for a,t in v.items()})


if __name__=="__main__":
    main()
