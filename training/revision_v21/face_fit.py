"""Standalone recovery of the visual-only head and its optical reference from blind fit data."""
from pathlib import Path
import io
import numpy as np
import cv2
from training.revision_v2.contracts import check,load,digest,verify,DEST
from training.revision_v2.sensors import workspace_camera
from .hold_reference import oblique_camera
from .contracts import HERE,OUT,REPORT,once
from .inspector_fit import train,pixels
from .inspector_rgb import descriptor
from .face import read

BLIND=OUT/"review/judge_fit/consensus.json"
WEIGHTS=OUT/"face/visual.npz"
CALIB=OUT/"face/optical.npz"
FIT=REPORT/"face-fit.json"


def matrices():
    out=[]
    for camera in (oblique_camera(),workspace_camera(1280,960)):
        A=camera.K@camera.R.T
        out.append(np.column_stack([A*.001,A@(np.asarray(DEST)-camera.eye)]))
    return np.stack(out)


def examples():
    fit=load(BLIND)
    check(fit["primary"]==digest(BLIND.parent/"primary.json") and
          fit["reference"]==digest(REPORT/"reference-check.json"),"Changed calibration")
    by={r["id"]:r for r in fit["rows"]}
    items=[by[r["slot"]] for r in load(REPORT/"review-assignments.json")["rows"] if r["role"]=="judge_fit"]
    check(len(items)==len(by)==len(fit["rows"])==48,"Only the blind fit")
    for r in items:
        check(r["consensus"]==(r["first"] if r["first"]==r["second"] else "u"),"Conflicting reader")
        f=OUT/"review/pairs"/r["id"]
        check(load(f/"started.json")["role"]=="judge_fit","Forbidden calibration")
        yield pixels(f,r),r["consensus"],r["seal"]


def build():
    vec,labels,poses,seals=[],[],[],[]
    P=matrices()
    for rgb,y,seal in examples():
        vec.append(descriptor(rgb))
        labels.append(y)
        pose=read(rgb,P)
        poses.append(pose.tolist() if pose is not None else None)
        seals.append(seal)
    blind=train(vec,labels)
    supported=np.array([p for p,y in zip(poses,labels) if p is not None and y=="s"])
    check(len(supported)>=8,"Insufficient triangulation")
    return blind,P,supported,[dict(reference=y,pose=p,seal=s) for p,y,s in zip(poses,labels,seals)]


def freeze():
    from .face import displacement
    from training.revision_v2.contracts import ROOT
    from .journal import bind
    check(not FIT.exists(),"A single fit")
    w,P,z,rows=build()
    # Compare against only the earlier blind-visual model after reconstruction.
    check(digest(w)==digest(OUT/"inspector/frozen/visual.npz"),"Changed visual head")
    anchor=[float(np.median(z[:,2])),float(np.median(z[:,7]-z[:,6]))]
    guard=max(.1,float(np.quantile([displacement(p,anchor) for p in z],.90,method="higher")))
    ref=anchor+[guard]
    check(0<guard<1.5,"Inadequate fit precision")
    buf=io.BytesIO()
    np.savez(buf,projection=P,reference=np.array(ref))
    once(WEIGHTS,w)
    once(CALIB,buf.getvalue())
    once(FIT,dict(n=len(rows),supported_positive=len(z),visual_sha=digest(w),value_sha=digest(CALIB),
        reference=ref,rows=rows,blind=digest(BLIND),refit_exact=True,mode="anonymous visual fit only"))
    bind("face-freeze",[FIT,BLIND,CALIB,WEIGHTS,ROOT/"plans/revision-v21-face.json",REPORT/"review-assignments.json",
          *(HERE/(k+".py") for k in ("face","face_fit","face_isolation","inspector_rgb","inspector_fit",
                                       "hold_reference","reference","review_labels"))],
         dict(n=48,initial=True,confirmation=False))
    print("Supported positives",len(z),"reference",ref)


if __name__=="__main__":
    cv2.setNumThreads(1)
    freeze()
