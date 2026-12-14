"""Blinded visual reference, separate from the trainable four-image reviewer.

Independent algorithmic second read against anonymous older camera exemplars.
It has no kinematics, action logs, commanded offset, hidden geometry or grade.
"""
import cv2
import numpy as np
from training.revision_v2.contracts import check, digest, load, verify
from training.revision_v2.visual_judge import BASE, pair
from .contracts import OLD, HERE, OUT, REPORT, once

REFERENCE=REPORT/"reference-check.json"


def crops(near,top):
    check(all(x.shape==(960,1280,3) and x.dtype==np.uint8 for x in (near,top)),"Review geometry")
    return near[344:674,364:890],top[190:520,660:1080]


def outline(rgb):
    # Orange silhouette boundary in native resolution. Deliberately avoid the
    # pooled bounding-box IoU that supplies the independent legacy control.
    mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(8,58,45),(20,255,255))
    cc,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    if cc<=1 or stats[1:,4].max()<120:
        return None
    tab=(labels==1+stats[1:,4].argmax()).astype(np.uint8)
    edges=tab-cv2.erode(tab,np.ones((3,3),np.uint8))
    return edges.astype(bool),cv2.distanceTransform(1-edges,cv2.DIST_L2,5)


def distance(a,b):
    if a is None or b is None:
        return 100.
    # A perched tab often preserves the centroid while moving just one end.
    return float(max(np.quantile(a[1][b[0]],.9),np.quantile(b[1][a[0]],.9)))


def past(role):
    check(role in ("judge_fit","judge_valid"),"Only previously closed visual reference data")
    d=BASE/role
    verify(d,load(d/"panels.json"))
    labels=load(d/"blind.json")
    check(labels["panels"]==digest(d/"panels.json"),"Changed blind reference")
    for item,answer in zip(load(d/"order.json"),labels["calls"],strict=True):
        f=OLD/"slots"/item["id"]
        check(digest(f/"seal.json")==item["seal"],"Changed historical image pair")
        files=load(f/"seal.json")
        verify(f,{k:files[k] for k in ("settled-comparison.png","settled-workspace.png")})
        yield pair(f),answer


class BoundaryRead:
    def __init__(self):
        self.templates=[[outline(v) for v in crops(*imgs)] for imgs,y in past("judge_fit") if y=="s"]
        check(len(self.templates)>=3,"Inadequate independent exemplars")

    def __call__(self,near,top):
        views=crops(near,top)
        # Conservative missingness. A broad invalidated patch is not a visible miss.
        if any(np.max(v.std((0,1)))<6. or np.mean(np.ptp(v,axis=2)==0)>.32 for v in views):
            return "u",None
        masks=[outline(v) for v in views]
        if masks[0] is None:
            return "m",None
        if masks[1] is None:
            return "u",None
        ds=min(max(distance(a,b) for a,b in zip(masks,t)) for t in self.templates)
        return "s" if ds<=5.0 else "m" if ds>=11.0 else "u",ds


def prequalify():
    cv2.setNumThreads(1)
    reference=BoundaryRead()
    rows=[]
    for pair_images,blind in past("judge_valid"):
        out,distance=reference(*pair_images)
        rows.append(dict(blind=blind,second=out,distance_px=distance))
    known=[r for r in rows if "u" not in (r["blind"],r["second"])]
    pos=sum(r["blind"]=="s" for r in known)
    false=sum(r["blind"]=="m" and r["second"]=="s" for r in known)
    correct=sum(r["blind"]==r["second"] for r in known)
    ok=len(known)>=.8*len(rows) and min(pos,len(known)-pos)>=3 and false==0 and correct>=.9*len(known)
    result=dict(scope="Earlier nominal camera pairs only. No staged, transfer or physical accuracy claim.",
                source=digest(HERE/"reference.py"),fit=digest(BASE/"judge_fit/blind.json"),
                challenge=digest(BASE/"judge_valid/blind.json"),rows=rows,known=len(known),
                correct=correct,positive=pos,negative=len(known)-pos,false_seats=false,passed=ok)
    once(REFERENCE,result)
    print({k:v for k,v in result.items() if k!="rows"})


if __name__=="__main__":
    prequalify()
