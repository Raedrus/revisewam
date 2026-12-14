"""Separate settled-image reviewer. This module has no action, geometry or PhysX input."""
import io
import random
import sys
from pathlib import Path
import cv2
import numpy as np
from .contracts import OUT,REPORT,check,digest,load,publish,serial

BASE=OUT/"review"


def masks(near,top):
    """Compare projected tab silhouettes in two independently calibrated review views."""
    def orange(rgb):
        hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        return cv2.inRange(hsv,(9,65,80),(19,255,255))
    a=orange(near[395:625,445:837])
    b=orange(top[212:507,718:1034])
    return np.concatenate([cv2.resize(x,(144,96),interpolation=cv2.INTER_AREA).reshape(-1)
                           for x in (a,b)]).astype(np.float32)/255.


class SettledRGBJudge:
    def __init__(self, positive):
        self.positive=positive
        check(positive.shape[1:]==(27648,) and len(positive)>=3, "Thin positive coverage")

    def predict(self,near,top):
        for frame in (near,top):
            check(frame.dtype==np.uint8 and frame.shape==(960,1280,3),"Invalid review view")
            if frame.std()<6:
                return "u",None
        x=masks(near,top)
        # Worst of the two soft-IoU distances under one common positive template.
        pos=self.positive.reshape(-1,2,13824)
        x=x.reshape(1,2,13824)
        distances=1.-np.minimum(x,pos).sum(-1)/np.maximum(x,pos).sum(-1).clip(1.)
        score=float(distances.max(-1).min())
        if score<=.15:
            return "s",score
        if score>=.45:
            return "m",score
        return "u",score


def pair(folder):
    def image(k):
        p=folder/("settled-"+k+".png")
        b=cv2.imread(str(p))
        check(b is not None,"Review missing")
        return cv2.cvtColor(b,cv2.COLOR_BGR2RGB)
    return image("comparison"),image("workspace")


def panel(role):
    from .registry import scheduled
    check(role in ("judge_fit","judge_valid"),"Wrong role")
    if role=="judge_valid":
        check((BASE/"judge.sha256.json").is_file(),"Judge must be frozen before review")
    ids=[r["slot"] for r in scheduled() if r["role"]==role]
    check(len(ids)==24,"Panel count")
    random.Random(74721 if role=="judge_fit" else 82657).shuffle(ids)
    entries=[]
    root=BASE/role
    for page in range(3):
        tiles=[]
        for i in range(8*page,8*page+8):
            folder=OUT/"slots"/ids[i]
            files=load(folder/"seal.json")
            check(all(digest(folder/k)==files[k] for k in ("settled-comparison.png","settled-workspace.png")),"Tampered image")
            near,top=pair(folder)
            a=near[362:663,398:865]
            b=top[200:501,696:1064]
            tile=np.hstack((a,b)).copy()
            cv2.putText(tile,str(i+1),(8,36),cv2.FONT_HERSHEY_DUPLEX,1.,(10,10,10),2,cv2.LINE_AA)
            tiles.append(tile)
            entries.append(dict(id=ids[i],seal=digest(folder/"seal.json")))
        img=np.vstack([np.hstack(tiles[j:j+2]) for j in range(0,8,2)])
        ok,buf=cv2.imencode(".png",cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
        check(ok,"Encode error")
        publish(root/f"{page}.png",buf.tobytes())
    publish(root/"order.json",entries)
    publish(root/"panels.json",{p.name:digest(p) for p in root.glob("*.png")}|{"order.json":digest(root/"order.json")})


def grade(role,calls):
    from .contracts import verify
    from .registry import PLAN
    check(role in ("judge_fit","judge_valid") and len(calls)==24 and set(calls)<=set("smu"),"Invalid labels")
    root=BASE/role
    verify(root,load(root/"panels.json"))
    labels=root/"blind.json"
    publish(labels,dict(calls=calls,panels=digest(root/"panels.json"),provenance="anonymous two-view assistant review"))
    items=[]
    for row in load(root/"order.json"):
        folder=OUT/"slots"/row["id"]
        check(digest(folder/"seal.json")==row["seal"],"Bad seal")
        items.append(pair(folder))
    if role=="judge_fit":
        positive=np.stack([masks(*x) for x,y in zip(items,calls,strict=True) if y=="s"])
        judge=SettledRGBJudge(positive)
        stream=io.BytesIO()
        np.save(stream,positive)
        publish(BASE/"positive.npy",stream.getvalue())
        publish(BASE/"judge.sha256.json",dict(model=digest(BASE/"positive.npy"),
                    labels=digest(labels),code=digest(__file__)))
        print("Sealed fit",len(positive))
        return
    judge=restore(qualified=False)
    pred=[judge.predict(*x) for x in items]
    cfg=load(PLAN)["judge"]
    known=[(p[0],y) for p,y in zip(pred,calls,strict=True) if y!="u" and p[0]!="u"]
    fp=sum(p=="s" and y=="m" for p,y in known)
    pos=sum(y=="s" for _,y in known)
    coverage=len(known)/len(items)
    accuracy=sum(p==y for p,y in known)/max(1,len(known))
    passed=(len(known)>=cfg["min_known"] and pos>=cfg["min_positive"] and len(known)-pos>=cfg["min_negative"]
            and fp<=cfg["max_false_seats"] and coverage>=cfg["min_coverage"] and accuracy>=cfg["min_accuracy"])
    report=dict(passed=passed,known=len(known),positive=pos,false_seats=fp,coverage=coverage,
                accuracy=accuracy,annotation=calls,predictions=pred,thresholds=cfg,
                review=digest(labels),model=digest(BASE/"judge.sha256.json"))
    publish(REPORT/"judge.json",report)
    print(report)


def restore(qualified=True):
    identity=load(BASE/"judge.sha256.json")
    check(identity["model"]==digest(BASE/"positive.npy") and identity["code"]==digest(__file__),"Judge changed")
    if qualified:
        r=load(REPORT/"judge.json")
        check(r["passed"] and r["model"]==digest(BASE/"judge.sha256.json"),"Unqualified judge")
    return SettledRGBJudge(np.load(BASE/"positive.npy",allow_pickle=False))


if __name__=="__main__":
    if len(sys.argv)==2:
        panel(sys.argv[1])
    else:
        grade(sys.argv[1],"".join(sys.argv[2:]))
