"""Fit-only visibility ablation. No post-qualification sensor substitution."""
import cv2
import numpy as np
from training.revision_v2.contracts import load,check,digest
from training.revision_v2.sensors import workspace_camera,tip_pose
from .contracts import REPORT,HERE,once
from .stereo_check import PRED,summarize
from .stereo import Estimate,space
from .geometry import Unseen
from .visibility import diagnostic
from .foreground_probe import fit_only
from .foreground import crop_pair
from .handoff_fit import packets
from .hold_reference import project


def plate(wr,ws,h,row):
    (wrist,overhead),_,(tip,rot)=crop_pair(wr,ws,h)
    image=overhead.copy()
    cam=workspace_camera(1280,960)
    origin=np.rint(cam.project(tip))-160
    for k,color in (("stereo",(227,20,20)),("wrist",(26,255,228))):
        p=np.asarray(row[k]["parameters"])
        contour=np.int32(project(space(h[-1],p),cam)-origin)
        cv2.polylines(image,[cv2.convexHull(contour)],True,color,1,cv2.LINE_AA)
    return np.vstack([overhead,image])


def main():
    cv2.setNumThreads(1)
    src=REPORT/"stereo-fit.json"
    parent=load(src)
    check(parent["source"]==digest(PRED),"Changed hypotheses")
    data=[]
    pictures=[]
    for r,x,y in zip(fit_only("handoff_fit"),load(PRED)["rows"],parent["rows"],strict=True):
        check(r["id"]==x["id"]==y["id"],"Different arrival")
        wr,ws,h=packets(r)
        trial=y["wrist"].copy()
        if trial["stable"]:
            try:
                m=diagnostic(wr,ws,h,Estimate(**x["wrist"]))
                trial.update(projection=m,stable=m["supported"])
                if not m["supported"]:
                    trial["reason"]="workspace_disagreement"
            except Unseen as e:
                trial.update(stable=False,reason=str(e))
            if len(pictures)<4 and "parameters" in x["stereo"]:
                pictures.append(plate(wr,ws,h,x))
        data.append(dict(**y,checked=trial))
    metrics=summarize(data,"checked")
    result=[r["checked"]["projection"] for r in data if r["measurable"] and "projection" in r["checked"]]
    metrics.update({key:float(np.median([v[key] for v in result])) for key in ("overlap","outside_px","missing_px")})
    path=REPORT/"handoff-projection.png"
    once(path,cv2.imencode(".png",np.hstack(pictures)[:,:,::-1])[1].tobytes())
    once(REPORT/"visibility-fit.json",dict(source=digest(src),metrics=metrics,rows=data,image=digest(path),
        code={f:digest(HERE/f) for f in ("visibility.py","visibility_check.py")},scope=
        "Diagnostic agreement on fit data. Projection rules overlap with the reference, so no independent validation."))
    print(metrics)


if __name__=="__main__":
    main()
