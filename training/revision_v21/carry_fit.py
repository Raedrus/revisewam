"""One small retrospective CARRY calibration. Only pre-placement sensors are admissible."""
from pathlib import Path
import time
import shutil
import cv2
import torch
import numpy as np
from training.revision_v2.actors import point_design
from training.revision_v2.features import wrist_points
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import camera, unpack
from training.revision_v2.contracts import ROOT, DEST, check, digest, load, publish, verify
from .contracts import PARENT, OUT, REPORT, HERE, once
from .journal import consumed, verify_authority, bind
from .stereo import estimate
from .geometry import Unseen

PLAN = ROOT/"plans/revision-v21-carry-residual.json"
LEDGER = REPORT/"carry-assignments.json"
FIT = REPORT/"carry-fit.json"
BASE = OUT/"carry"
TRAIN = "carry_practice"
TEST = "carry_comparison"
AUTH = REPORT/(TRAIN+"-authority.json")
LOCK = REPORT/(TEST+"-authority.json")


def design(wrist):
    return point_design(torch.from_numpy(wrist_points(wrist))).numpy()[:3].astype(float)


def regress(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    check(x.ndim==2 and x.shape==(len(y),3) and (x[:,0]==1.).all() and
          np.isfinite(x).all() and np.isfinite(y).all() and len(y)>=3,"Bad fit matrix")
    v=x[:,1:]
    mu=v.mean(0)
    sd=np.maximum(v.std(0),.01)
    z=(v-mu)/sd
    slopes=np.linalg.solve(z.T@z+np.eye(2),z.T@(y-y.mean()))/sd
    return {"parent":np.zeros(3), "constant":np.array([y.mean(),0.,0.]),
            "conditioned":np.r_[y.mean()-mu@slopes,slopes]}


def observe(folder,require_halt=True):
    seq=unpack(folder/"motion.npz")
    q=seq["q"]
    idx=np.flatnonzero(seq["stage"]==1)
    if require_halt:
        check(np.all(seq["stage"]<2),"Place data in practice")
    if not len(idx):
        return {}
    start,t=int(idx[0]),int(idx[-1]+1)
    if not (folder/"arrival-wrist.png").exists():
        return {}
    check(t in seq["frames"] and start in seq["frames"] and t>=4,"Stale exposure")
    # Wrist-only estimate uses no workspace edges. The ordinary view is supplied
    # to the shared image-shape / calibration checker and never to the fit cost.
    w=camera(folder/"arrival-wrist.png")
    s=camera(folder/"arrival-workspace.png")
    data=dict(x=design(camera(folder/"lift-wrist.png")).tolist(),arrival=t)
    try:
        fit=estimate(w,s,q[t-4:t+1],wrist_only=True)
    except Unseen:
        return data
    if fit.stable:
        tip,R,_=tip_pose(q[t])
        center=1000.*tip+R@(np.asarray(fit.parameters[:3])*[1.,-1.,-1.])
        data.update(error_mm=float(center[0]-DEST[0]*1000.),params=fit.parameters)
    return data


def create_bundle(name,delta):
    check(name in ("conditioned","constant"),"Invalid branch")
    source=load(PARENT/"bundle.json")
    verify(PARENT,source)
    dst=BASE/name
    dst.mkdir(parents=True,exist_ok=False)
    for k in source:
        if k!="carry.pt":
            shutil.copyfile(PARENT/k,dst/k)
    weights=torch.load(PARENT/"carry.pt",map_location="cpu",weights_only=True)
    weights["endpoint"][:3,0]+=torch.as_tensor(delta*.001,dtype=weights["endpoint"].dtype)
    torch.save(weights,dst/"carry.pt")
    lineage=dict(source,**{"carry.pt":digest(dst/"carry.pt")})
    publish(dst/"bundle.json",lineage)
    verify(dst,lineage)
    return digest(dst/"bundle.json")


def study(data):
    samples=[r for r in data if "error_mm" in r]
    check(len(samples)>=18,"Insufficient stable practice")
    x=np.asarray([r["x"] for r in samples])
    y=-np.array([r["error_mm"] for r in samples])
    g=np.array([r["group"] for r in samples])
    check(len(set(g))>=9,"Insufficient independent parents")
    cv={}
    for group in sorted(set(g)):
        test=g==group
        model=regress(x[~test],y[~test])
        for arm,w in model.items():
            cv.setdefault(arm,[]).extend(abs(x[test]@w-y[test]).tolist())
    w=regress(x,y)
    check(all(np.max(abs(x@v))<=12. for v in w.values()),"Out of range training correction")
    return dict(n=len(y),parents=len(set(g)),heldout_mae_mm={k:float(np.mean(v)) for k,v in cv.items()},
          delta_mm={k:v.tolist() for k,v in w.items()})


def fit():
    cv2.setNumThreads(1)
    ctx=verify_authority(TRAIN,digest(AUTH))
    schedule=load(LEDGER)["rows"]
    records=[]
    for row in schedule:
        if row["role"]!=TRAIN:
            continue
        path=BASE/"practice"/row["slot"]
        check(consumed(path,row,digest(AUTH)),"No charge")
        info=load(path/"outcome.json")
        check(not info["assistance"] and info["source"]=="actor" and
              info["actor"]==ctx["parent"] and "place_entry" not in info,"Invalid input")
        records.append(dict(slot=row["slot"],group=row["group"],seal=digest(path/"seal.json"),
                       status=info["status"],**observe(path)))
    check(len(records)==ctx["n"]==24,"Uncharged practice")
    state=study(records)
    hashes={"parent":digest(PARENT/"bundle.json")}
    for name in ("constant","conditioned"):
        hashes[name]=create_bundle(name,np.array(state["delta_mm"][name]))
    once(FIT,dict(rows=records,authority=digest(AUTH),**state,bundles=hashes,frozen_ns=time.time_ns()))
    bind(TEST,[AUTH,LEDGER,FIT,PLAN,*(BASE/k/"bundle.json" for k in ("constant","conditioned")),
              HERE/"carry_fit.py",HERE/"carry_probe.py",HERE/"carry_score.py"],
         dict(n=72,fit=digest(FIT),bundles=hashes,place=ctx["place"],confirmation=False))
    print("Practice closed",state)


if __name__=="__main__":
    fit()
