"""Forecast a held-out camera contour. Zero actuator or grading privileges."""
import sys
from dataclasses import asdict
import cv2
import numpy as np
from training.revision_v2.contracts import ROOT,load,check,digest,verify
from training.revision_v2.replay import camera,unpack
from .contracts import OUT,HERE,REPORT,DESIGN,once
from .journal import bind,verify_authority
from .stereo import estimate,space
from .visibility import diagnostic
from .geometry import Unseen

KEY="contrast_projection_diagnostic"
PLAN=ROOT/"plans/revision-v21-projection.json"
ASSIGN=REPORT/"contrast-assignments.json"
READY=OUT/"contrast_blind/anonymous.json"
AUTH=REPORT/(KEY+"-authority.json")
PRED=REPORT/"projection-locked.json"
OUTCOME=REPORT/"projection-test.json"
NAMES=("wrist","joint","checked")


def register():
    check(not any(x.exists() for x in (ASSIGN,AUTH,PRED,OUTCOME,READY)),"Already acquired")
    check(load(PLAN)["design"]==digest(DESIGN),"Wrong plan")
    files=[PLAN,DESIGN,ROOT/"plans/revision-v21-contrast.json",ROOT/"training/revision_v2/sensors.py",
            REPORT/"visibility-fit.json",REPORT/"stereo-fit-predictions.json"]
    files.extend(HERE/(k+".py") for k in ("projection_probe","visibility","stereo","foreground",
                      "handoff","geometry","hold_reference","contracts","journal"))
    print(bind(KEY,files,dict(cost=0,updates=False,n=128)))


def hypotheses(wr,ws,h):
    results={}
    for key in NAMES[:2]:
        try:
            fit=estimate(wr,ws,h,wrist_only=key=="wrist")
            results[key]=dict(stable=fit.stable,parameters=fit.parameters if fit.stable else None,
                    reason="ok" if fit.stable else "fit")
            if key=="wrist" and fit.stable:
                projection=diagnostic(wr,ws,h,fit)
                results["checked"]=(results["wrist"].copy() if projection["supported"]
                    else dict(stable=False,reason="projection",parameters=None))
        except Unseen as e:
            results.setdefault(key,dict(stable=False,reason=str(e),parameters=None))
            if key=="wrist":
                results["checked"]=dict(stable=False,reason=str(e),parameters=None)
    results.setdefault("checked",results["wrist"].copy())
    return results


def predict(slot):
    path=OUT/"slots"/slot
    f=path/"seal.json"
    seal=load(f)
    # No external camera or outcome is passed to the predictor. Select the
    # single synchronized boundary from the zero-based exposure sequence.
    row=dict(slot=slot,seal=digest(f))
    if "arrival-wrist.png" not in seal:
        check("arrival-workspace.png" not in seal and "arrival-comparison.png" not in seal,"Lost camera")
        return dict(**row,images=False)
    verify(path,{k:seal[k] for k in ("arrival-wrist.png","arrival-workspace.png","motion.npz")})
    m=unpack(path/"motion.npz")
    t=int(np.flatnonzero(m["stage"]==1)[-1])+1
    check(t in m["frames"] and t>=4,"Stale exposure")
    h=m["q"][t-4:t+1]
    pred=hypotheses(camera(path/"arrival-wrist.png"),camera(path/"arrival-workspace.png"),h)
    return dict(**row,images=True,observed=t,predictions=pred)


def lock():
    key=digest(AUTH)
    ctx=verify_authority(KEY,key)
    verify_authority("contrast_probe",load(READY)["authority"])
    check(not PRED.exists() and not OUTCOME.exists(),"Already sealed")
    assigned=load(ASSIGN)["rows"]
    check(len({r["slot"] for r in assigned})==len(assigned)==ctx["n"],"Missing actions")
    rows=[predict(token) for token in sorted(r["slot"] for r in assigned)]
    once(PRED,dict(authority=key,source=digest(ASSIGN),rows=rows))
    print("Held-out view forecasts sealed",len(rows))


def compare(row):
    from .hold_reference import oblique_camera,visible_hull,project,outline
    if not row["images"]:
        return {}
    d=OUT/"slots"/row["slot"]
    check(digest(d/"seal.json")==row["seal"],"Observation changed")
    f=load(d/"seal.json")
    verify(d,{k:f[k] for k in ("arrival-comparison.png","motion.npz")})
    q=unpack(d/"motion.npz")["q"][row["observed"]]
    try:
        observed=outline(visible_hull(camera(d/"arrival-comparison.png")))
    except Unseen:
        return {}
    rows={}
    for key,op in row["predictions"].items():
        if not op["stable"]:
            continue
        points=space(q,np.asarray(op["parameters"]))
        delta=outline(project(points,oblique_camera()))-observed
        overlap=float(np.mean(abs(delta)<3.5))
        outside=float(np.quantile(np.maximum(-delta,0.),.95))
        rows[key]=dict(overlap=overlap,outside=outside,median_px=float(np.median(abs(delta))),
                       consistent=overlap>=.32 and outside<=4.)
    return rows


def summaries(rows):
    common=[r for r in rows if set(r["tests"])==set(NAMES)]
    def metric(key):
        selected=[r["tests"][key] for r in rows if key in r["tests"]]
        def med(x):
            return float(np.median(x)) if x else None
        return dict(issued=sum(r["images"] and r["predictions"][key]["stable"] for r in rows),
                comparable=len(selected),consistent=sum(x["consistent"] for x in selected),
                median_px=med([x["median_px"] for x in selected]),
                common_consistent=sum(r["tests"][key]["consistent"] for r in common),
                common_px=med([r["tests"][key]["median_px"] for r in common]))
    return dict(n=len(rows),arrivals=sum(r["images"] for r in rows),common=len(common),
                estimates={k:metric(k) for k in NAMES})


def read():
    pred=load(PRED)
    verify_authority(KEY,pred["authority"])
    check(pred["source"]==digest(ASSIGN),"Changed cohort")
    cases={r["slot"]:r for r in load(ASSIGN)["rows"]}
    rows=[]
    for r in pred["rows"]:
        x=cases[r["slot"]]
        rows.append(dict(**r,condition=x["mode"]+"-"+x["layout"],tests=compare(r)))
    by={k:summaries([x for x in rows if x["condition"]==k]) for k in sorted({r["condition"] for r in rows})}
    once(OUTCOME,dict(predictions=digest(PRED),summary=summaries(rows),by_condition=by,rows=rows,
                      scope="Held-out camera consistency only. No verified transitions or qualification."))
    print(summaries(rows))


if __name__=="__main__":
    cv2.setNumThreads(1)
    {"register":register,"lock":lock,"read":read}[sys.argv[1]]()
