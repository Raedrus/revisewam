"""Does changing only non-object RGB alter the reviewer on closed controls?

Identify a conservative projected region in each settled view. Protect its
entire convex hull plus a margin. Replace farther pixels from this attempt's
own empty reference. This changes only the model input, never an observation
on disk or the evidence record. Diagnostic only.
"""
from dataclasses import replace
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import load,check,digest
from .contracts import OUT,REPORT,HERE,once
from .review_fit import Reviewer,CAL
from .review import encode,verdict
from .review_labels import inputs,STORE
from .review_intervention import summarize

BOXES=(np.s_[344:674,364:890],np.s_[190:520,660:1080])


def protect(empty,full,box,margin):
    before,after=empty[box],full[box]
    m=cv2.inRange(cv2.cvtColor(after,cv2.COLOR_RGB2HSV),(8,58,45),(20,255,255))
    cc,_,stats,_=cv2.connectedComponentsWithStats(m,8)
    check(cc>=2 and stats[1:,4].max()>500,"Insufficient orange contour")
    # Keep all orange-colored pixels, including disconnected fragments.
    points=cv2.findNonZero(m)
    hull=cv2.convexHull(points)
    shield=cv2.fillConvexPoly(np.zeros_like(m),hull,255)
    dist=cv2.distanceTransform(255-shield,cv2.DIST_L2,5)
    handle=dist>margin
    im=full.copy()
    im[box][handle]=before[handle]
    check(np.array_equal(im[box][m>0],after[m>0]),"Foreground changed")
    difference=np.abs(after.astype(np.float32)-before)
    pixel=difference.max(-1)>16
    return im,dict(area=int(np.count_nonzero(m)),preserved=int((~handle).sum()),
        changes_removed=int((pixel & handle).sum()),delta_removed=float(difference[handle].sum()),
        background_fraction=float(difference[handle].sum()/max(1.,float(difference.sum()))))


def variants(packet,margin):
    near,kn=protect(packet.empty_near,packet.settled_near,BOXES[0],margin)
    top,kt=protect(packet.empty_top,packet.settled_top,BOXES[1],margin)
    return dict(clean_near=replace(packet,settled_near=near),
                clean_top=replace(packet,settled_top=top),
                clean_both=replace(packet,settled_top=top,settled_near=near)),dict(near=kn,top=kt)


def score(p,net,threshold):
    x,q=encode(p)
    tests={"original":(x,q)}
    changes={}
    for margin in (8,24):
        group,metric=variants(p,margin)
        changes[str(margin)]=metric
        for label,obs in group.items():
            name=label+"_"+str(margin)
            f,v=encode(obs)
            tests[name]=(f,v)
            if label=="clean_both":
                tests[name+"_fixed_quality"]=(f,q)
    a,b=(torch.tensor(np.stack(v),device=net.device) for v in zip(*tests.values(),strict=True))
    s=net.scores(a,b)
    return dict(changes=changes,tests={k:dict(call=verdict(u,quality,threshold),seat=float(u[0]))
         for (k,(_,quality)),u in zip(tests.items(),s,strict=True)})


def run():
    cv2.setNumThreads(1)
    path=REPORT/"review-intervention.json"
    records=load(path)
    controls=load(REPORT/"control-review.json")
    check(records["source"]==digest(REPORT/"control-review.json"),"Unsealed controls")
    samples={x["id"]:x for x in controls["rows"]}
    donors={x["id"]:x for x in load(STORE/"judge_fit/consensus.json")["rows"]}
    net=Reviewer()
    cut=load(CAL)["threshold"]
    rows=[]
    cache={}
    for r in records["rows"]:
        key=r["id"]
        a=inputs(samples[key],OUT/"slots"/key)
        live=score(a,net,cut)
        if r["donor"] not in cache:
            cache[r["donor"]]=score(inputs(donors[r["donor"]]),net,cut)
        check(live["tests"]["original"]["call"]==samples[key]["call"],"Frozen result drift")
        rows.append(dict(id=key,arm=r["arm"],live=live,staged=cache[r["donor"]],donor=r["donor"]))
    by={}
    for arm in sorted({r["arm"] for r in rows}):
        by[arm]={k:summarize([r[k] for r in rows if r["arm"]==arm]) for k in ("live","staged")}
    once(REPORT/"review-context.json",dict(source=digest(path),code=digest(HERE/"review_context.py"),
            rows=rows,by_arm=by,scope="Post hoc input interventions on controls. Never an alternative grade."))
    for k,v in by["selected"].items():
        print(k,{name:(x["calls"],round(x["mean_seat"],3)) for name,x in v.items()})


if __name__=="__main__":
    run()
