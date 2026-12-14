"""Matched-pose supervision with training-only leave-one-parent-out diagnostics."""
from collections import Counter
import io
import time
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from training.revision_v2.contracts import check,digest,load
from .contracts import OUT,REPORT,HERE,once
from .inspector_fit import pixels,FROZEN,AUTH
from .inspector_rgb import descriptor,decode
from .matched_rgb import MASKS,NAMES,unpack,measures
from .journal import bind,verify_authority

ROOT=OUT/"inspector/matched"
TARGET=ROOT/"initial.json"
SOURCE=REPORT/"inspector-matched-eligibility.json"
FIT=REPORT/"inspector-matched-fit.json"
WEIGHTS=ROOT/"matched.npz"
FREEZE=REPORT/"inspector-matched-freeze-authority.json"


def check_start():
    check(not any((REPORT/(name+"-authority.json")).exists() for name in ("inspector_challenge","inspector_execution")),
          "Cannot fit once testing starts")
    verify_authority("inspector-freeze",digest(AUTH))
    verify_authority("inspector-matched",digest(REPORT/"inspector-matched-authority.json"))


def feed():
    a=load(SOURCE)
    check(a["source"]==digest(HERE/"inspector_matched_teacher.py") and a["targets"]==digest(TARGET),
          "Bad teacher receipt")
    enrollment=ROOT/"inspector_fit.json"
    check(load(TARGET)["enrollment"]==a["enrollment"]==digest(enrollment),"Unsealed fit")
    verify_authority("inspector_fit",load(enrollment)["authority"])
    rows=load(TARGET)["rows"]
    check(len(rows)==192 and all(set(r)=={"id","seal","target","group","mm"} for r in rows) and
          [dict(id=r["id"],seal=r["seal"]) for r in rows]==load(enrollment)["items"],"Training fields or identity")
    labels,groups,vectors,mm=[],[],[],[]
    for r in rows:
        z=descriptor(pixels(ROOT/"pairs"/r["id"],r))
        if z is not None:
            labels.append(r["target"]=="s")
            groups.append(r["group"])
            vectors.append(z)
            mm.append(r["mm"])
    return tuple(np.asarray(v) for v in (vectors,labels,groups,mm))


def fit(z,labels,groups,mm):
    check(len(z)>=96 and len(set(groups))>=20 and min(labels.sum(),(~labels).sum())>=24,
          "Insufficient visible support")
    center=np.median(z,axis=0)
    scale=np.maximum(np.std(z,axis=0),1.)
    w=np.zeros((3,81,4))
    support=np.zeros(3)
    y=labels.astype(float)
    for j,mask in enumerate(MASKS):
        x=((z-center)/scale)[:,mask]
        support[j]=max(4.,2.*np.quantile(np.mean(x*x,axis=1),.99))
        x=np.column_stack((np.ones(len(x)),x))
        def objective(a):
            v=x@a
            reg=a.copy()
            reg[0]=0
            return np.sum(np.logaddexp(0,v)-y*v)+.5*(reg@reg),x.T@(expit(v)-y)+reg
        opt=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":500})
        check(opt.success,"Unconverged logit head")
        w[j,:x.shape[1],0]=opt.x
        # Squared centered errors equal the mean of all squared pairwise
        # difference errors within a pose, up to a factor of two.
        dx,dy=x.copy(),np.clip(mm,-12,12)
        for group in np.unique(groups):
            use=groups==group
            dx[use]-=dx[use].mean(0)
            dy[use]-=dy[use].mean(0)
        eye=np.eye(x.shape[1])
        eye[0,0]=0.
        w[j,:x.shape[1],1:]=np.linalg.solve(x.T@x+dx.T@dx+4*eye,x.T@np.clip(mm,-12,12)+dx.T@dy)
    stream=io.BytesIO()
    np.savez(stream,center=center,scale=scale,weights=w,support=support)
    return stream.getvalue()


def diagnostics(data):
    fallback=decode((FROZEN/"inspector.npz").read_bytes())
    z,y,g,mm=data
    counts={k:Counter() for k in NAMES}
    errors={k:[] for k in NAMES if k!="binary"}
    for group in np.unique(g):
        rest=g!=group
        proxy=unpack(fit(*(v[rest] for v in data)))
        for i in np.flatnonzero(~rest):
            for k,(c,_,lo,hi,supported) in zip(NAMES,measures(z[i],proxy,fallback),strict=True):
                counts[k][("s" if y[i] else "m")+c.decode()]+=1
                if k!="binary" and supported:
                    errors[k].append(abs(hi-mm[i,1]))
    return dict(parent_folds=len(np.unique(g)),eligible=len(z),matrix={k:dict(v) for k,v in counts.items()},
           high_error_mm={k:dict(n=len(v),mae=float(np.mean(v)) if v else None) for k,v in errors.items()})


def run():
    cv2.setNumThreads(1)
    check_start()
    data=feed()
    blob=fit(*data)
    metrics=diagnostics(data)
    check_start()
    once(WEIGHTS,blob)
    once(FIT,dict(targets=digest(TARGET),teacher=digest(SOURCE),fallback=digest(AUTH),weights=digest(WEIGHTS),
         assignments=192,groups=32,folds=metrics,frozen_ns=time.time_ns(),no_test_access=True,
         decision="Fixed comparison. No tuning on folds or assessment. Support and cutoffs fixed in source."))
    files=[WEIGHTS,FIT,SOURCE,AUTH,REPORT/"inspector-matched-authority.json",REPORT/"inspector-isolation.json",
        *(HERE/(k+".py") for k in ("matched_fit","matched_rgb","inspector_matched_teacher",
            "inspector_rgb","inspector_lock","matched_lock","matched_audit"))]
    bind("inspector-matched-freeze",files,dict(selection=False,attempts=128,challenge=128,
         inputs="Four synchronized images only",primary="dense",threshold=[.35,.65]))
    print(metrics)


if __name__=="__main__":
    run()
