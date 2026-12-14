"""No optimization on evaluation data. All optical checks are fit-only."""
from dataclasses import asdict
from collections import Counter
import cv2
import numpy as np
from training.revision_v2.contracts import check,load,digest
from .contracts import HERE,REPORT,once
from .handoff_fit import STORE,packets
from .foreground_probe import fit_only
from .stereo import estimate,space
from .geometry import Unseen
from .handoff import location,gate
from .hold_reference import oblique_camera,visible_hull,outline,project

PRED=REPORT/"stereo-fit-predictions.json"


def predictions():
    rows=[]
    for item in fit_only("handoff_fit"):
        wr,ws,h=packets(item)
        found={}
        for k in ("stereo","wrist"):
            try:
                found[k]=asdict(estimate(wr,ws,h,wrist_only=k=="wrist"))
            except Unseen as e:
                found[k]=dict(reason=str(e),stable=False)
        rows.append(dict(id=item["id"],seal=item["seal"],**found))
    once(PRED,dict(code={k:digest(HERE/k) for k in ("stereo.py","foreground.py","stereo_check.py")},rows=rows,
         source=digest(STORE/"handoff_fit/reference.json")))


def summarize(rows,k):
    known=[r for r in rows if r["measurable"]]
    selected=[r for r in known if r[k]["stable"]]
    def measure(name):
        values=[r[k][name] for r in selected if r[k][name] is not None]
        return np.quantile(values,[.5,.9,1.]).tolist() if values else None
    return dict(n=len(rows),known=len(known),accepted=len(selected),
           unmeasured_stable=sum(not x["measurable"] and x[k]["stable"] for x in rows),
           valid=sum(r["reference"] is True for r in known),invalid=sum(r["reference"] is False for r in known),
           accepted_valid=sum(r[k]["choice"] is True and r["reference"] is True for r in selected),
           accepted_invalid=sum(r[k]["choice"] is True and r["reference"] is False for r in selected),
           centre_mm=measure("centre_error"),oblique_px=measure("visible_error_px"),
           outside_px=measure("outside_px"),
           reason=dict(Counter(x[k]["reason"] for x in rows)))


def evaluate():
    rows=[]
    for old,pred in zip(fit_only("handoff_fit"),load(PRED)["rows"],strict=True):
        check(old["id"]==pred["id"] and old["seal"]==pred["seal"],"Unaligned sensor")
        _,_,h,comparison=packets(old,True)
        row=dict(id=old["id"],measurable=bool(old["pose"]),reference=old["valid"])
        for k in ("stereo","wrist"):
            v=pred[k]
            if not v["stable"]:
                row[k]=dict(stable=False,reason=v.get("reason","conditioning_or_fit"))
                continue
            xyz=space(h[-1],np.asarray(v["parameters"]))
            try:
                d=outline(project(xyz,oblique_camera()))-outline(visible_hull(comparison))
                outside=float(np.quantile(np.maximum(-d,0.),.95))
                err=float(np.median(np.abs(d)))
            except Unseen:
                outside=err=None
            centre=np.asarray(v["parameters"][:3])
            error=float(np.linalg.norm(centre-np.asarray(old["pose"]["centre_mm"]))) if old["pose"] else None
            row[k]=dict(stable=True,reason="stable",centre_error=error,
                outside_px=outside,visible_error_px=err,choice=gate(h[-1],location(h[-1],centre)))
        rows.append(row)
    metrics={k:summarize(rows,k) for k in ("wrist","stereo")}
    once(REPORT/"stereo-fit.json",dict(source=digest(PRED),rows=rows,metrics=metrics,
        scope="Input observability diagnosis. The optical reference shares evidence. No handoff qualification."))
    print(metrics)


if __name__=="__main__":
    cv2.setNumThreads(1)
    predictions()
    evaluate()
