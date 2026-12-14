"""Initial supervised fit on anonymous RGB and a minimal fit-only export. No physics dependency."""
from collections import Counter
import io
import time
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from training.revision_v2.contracts import ROOT,load,digest,check,verify
from .contracts import OUT,REPORT,HERE,once
from .journal import bind,verify_authority
from .inspector_rgb import descriptor,features,evaluate,decode,SHAPE

BASE=OUT/"inspector"
FROZEN=BASE/"frozen"
FIT=REPORT/"inspector-fit.json"
AUDIT=REPORT/"inspector-eligibility.json"
AUTH=REPORT/"inspector-freeze-authority.json"
FRAMES=tuple(f"{t}-{v}.png" for t in ("start","settled") for v in ("comparison","workspace"))


def pixels(d,token):
    check(digest(d/"seal.json")==token["seal"],"Detached RGB")
    rec=load(d/"seal.json")
    verify(d,{k:rec[k] for k in FRAMES})
    imgs=np.stack([cv2.cvtColor(cv2.imread(str(d/k),cv2.IMREAD_UNCHANGED),cv2.COLOR_BGR2RGB) for k in FRAMES])
    check(imgs.dtype==np.uint8 and imgs.shape==SHAPE,"Incomplete packet")
    return imgs


def train(vec,y,mm=None):
    ok=[i for i,(v,c) in enumerate(zip(vec,y,strict=True)) if v is not None and c in ("s","m")]
    t=np.array([y[i]=="s" for i in ok],float)
    check(min(t.sum(),len(t)-t.sum())>=4,"Insufficient visible examples")
    center=np.median([vec[i] for i in ok if y[i]=="s"],axis=0)
    x=np.stack([features(vec[i],center) for i in ok])
    w=np.zeros((x.shape[1],4))
    def objective(a):
        z=x@a
        reg=a.copy()
        reg[0]=0
        return np.sum(np.logaddexp(0,z)-t*z)+.125*(reg@reg),x.T@(expit(z)-t)+.25*reg
    opt=minimize(objective,w[:,0],jac=True,method="L-BFGS-B",options={"maxiter":500})
    check(opt.success,"Classifier did not converge")
    w[:,0]=opt.x
    if mm is not None:
        use=[j for j,i in enumerate(ok) if mm[i] is not None]
        v=x[use]
        target=np.clip(np.array([mm[ok[j]] for j in use]),-12,12)
        check(target.shape==(len(v),3) and len(v)>=12,"Missing clearance support")
        penalty=np.eye(v.shape[1])*.35
        penalty[0,0]=0
        w[:,1:]=np.linalg.solve(v.T@v+penalty,v.T@target)
    f=io.BytesIO()
    np.savez(f,center=center,weights=w,use_mm=np.array([float(mm is not None)]))
    return f.getvalue()


def run():
    cv2.setNumThreads(1)
    verify_authority("inspector-plan",digest(REPORT/"inspector-plan-authority.json"))
    target=BASE/"initial-targets.json"
    info=load(AUDIT)
    check(digest(target)==info["targets"] and info["reader"]==digest(HERE/"inspector_teacher.py"),"Detached fit")
    check(not (OUT/"contrast_blind/anonymous.json").exists(),"No late fitting")
    ref=OUT/"review/judge_fit/consensus.json"
    labels={(r["id"],r["seal"]):r["consensus"] for r in load(ref)["rows"]}
    rows=load(target)["rows"]
    keys=[(r["id"],r["seal"]) for r in rows]
    check(len(rows)==len(set(keys))==48 and set(keys)==set(labels)==
          {(r["id"],r["seal"]) for r in info["eligible"]},"Unregistered training source")
    vec=[descriptor(pixels(OUT/"review/pairs"/r["id"],r)) for r in rows]
    calls={}
    paths=[]
    for name,y,mm in (("visual",[labels[k] for k in keys],None),
                      ("inspector",[r["target"] for r in rows],[r["mm"] for r in rows])):
        data=train(vec,y,mm)
        model=decode(data)
        p=FROZEN/(name+".npz")
        once(p,data)
        paths.append(p)
        calls[name]=dict(Counter(k+evaluate(v,model)[0].decode() for k,v in zip(y,vec)))
    once(FIT,dict(plan=digest(REPORT/"inspector-plan-authority.json"),eligibility=digest(AUDIT),
        fit_resubstitution_only=calls,weights={p.name:digest(p) for p in paths},visual_labels=digest(ref),
        targets=digest(target),frozen_ns=time.time_ns(),before_contrast_schedule=not (REPORT/"contrast-assignments.json").exists(),
        before_exposure=True,n=len(rows),scope="No selection, calibration or qualification"))
    bind("inspector-freeze",[FIT,AUDIT,*paths,REPORT/"inspector-plan-authority.json",
        *(HERE/("inspector_"+n+".py") for n in ("rgb","fit","teacher"))],
        dict(decision="p >= .65 with consistent clearance, p <= .35 miss, otherwise unknown",
        evaluation="contrast_probe",attempts=128))
    print(load(FIT))
if __name__=="__main__":
    run()
