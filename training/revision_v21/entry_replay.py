"""Sensor lookup -> independently initialized neural policy, on sealed snapshots.

This is a direct recognition comparator with no predictive backup. The lookup
never gets assignment, previous action, clock, skill, record ID or outcome.
Only the selected actor receives a goal and the previous command. No dispatch.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import random
import cv2
import numpy as np
from training.revision_v2.contracts import DEST,ControlV2,PickupV2,check,load,digest,verify
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import pickup_frame
from training.revision_v2.features import wrist_points
from training.revision_v2_progress.model import OPTIONS,Reading
from .route_baseline import history,references,SOURCE
from .route_actor import START,RoutedActor
from .contracts import HERE,REPORT,OUT,Observation21,once
from .views import Views21
from .executor import LOG,guarded


def choose(model,views,history):
    return model.direct(Reading(views,history))


def propose(model,worker,obs,intent):
    check(type(obs) is Observation21 and obs.tick==obs.exposure==0,"Non-anonymous clock")
    views=Views21.observe(obs.workspace,obs.wrist).legacy()
    choice=choose(model,views,obs.history)
    if choice=="stop":
        return choice,None,None,None
    j=OPTIONS.index(choice)
    goal=np.asarray(DEST,dtype=np.float32)
    if j==0:
        xyz,axis=pickup_frame(obs.workspace,obs.wrist,obs.history[-1])
        goal=grasp_goal(dict(tab_xyz=xyz,tab_axis=axis),intent)
    a,b=((0,1),(1,2),(3,2))[j]
    p=ControlV2(obs.history,obs.previous,views[b],views[a],0,0,j,goal)
    raw,wire=worker.predict(p,wrist_points(obs.wrist),START)
    target,_,flags,_,_=guarded(obs.history[-1],raw,j,"P1",0)
    return choice,wire,raw,(target,flags)


def probe(row,name,worker,model):
    folder=OUT/"slots"/row["slot"]
    check(digest(folder/"seal.json")==row["seal"],"Wrong source")
    seal=load(folder/"seal.json")
    names=[name+"-"+tag+".png" for tag in ("workspace","wrist")]
    verify(folder,{k:seal[k] for k in (*names,"motion.npz","motor.bin","outcome.json")})
    motion=unpack(folder/"motion.npz")
    t=load(folder/"outcome.json")["boundaries"][name]
    q=np.vstack([motion["initial"][:-1],motion["q"]])[t:t+5]
    prev=motion["targets"][t-1] if t else motion["rest"]
    obs=Observation21(*(camera(folder/k) for k in names),q,prev,0,0)
    choice,wire,raw,guard=propose(model,worker,obs,PickupV2(*row["goal"]))
    # The comparison only opens after the policy finished.
    ref=dict(start="grasp",lift="carry",arrival="place",withdrawal="stop")[name]
    result=dict(slot=row["slot"],seal=row["seal"],reference=ref,choice=choice,packet=wire,
                agreement=ref==choice,exact=None,target=None)
    if raw is None:
        return result
    result["target"]=digest(guard[0].tobytes())
    if ref=="stop":
        result["exact"]=False
        return result
    old=np.fromfile(folder/"motor.bin",dtype=LOG)[t]
    check(int(old["stage"])==OPTIONS.index(ref),"Wrong clock")
    width=280 if ref=="place" else 152
    result["exact"]=bool(choice==ref and np.array_equal(old["raw"][:width],raw[:width]) and
            raw[-1]==old["raw"][-1] and np.array_equal(guard[0],old["target"]) and
            int(old["reason"])==guard[1])
    return result


def run():
    cv2.setNumThreads(1)
    model,_=references(*history())
    source=load(SOURCE)
    report=REPORT/"progress-transfer.json"
    check(load(report)["source"]==digest(SOURCE) and len(source["rows"])==42,"Not a closed cohort")
    items=[(r,k) for r in source["rows"] for k in ("start","lift","arrival","withdrawal")]
    random.Random(21827).shuffle(items)
    with TemporaryDirectory(prefix="rw21-blind-entry-") as tmp:
        worker=RoutedActor(Path(tmp))
        try:
            rows=[probe(r,k,worker,model) for r,k in items]
        finally:
            worker.close()
    old={(r["slot"],r["reference"]):r["nearest"] for r in load(report)["rows"] if r["reference"]!="interior"}
    check(all(old[r["slot"],r["reference"]]==r["choice"] for r in rows),"Recognition changed")
    metrics=dict(n=len(rows),agree=sum(r["agreement"] for r in rows),
                 emitted=sum(r["target"] is not None for r in rows),exact=sum(r["exact"] is True for r in rows))
    once(REPORT/"entry-shadow.json",dict(actor=worker.identity,source=digest(SOURCE),
         baseline=digest(report),code=digest(HERE/"entry_replay.py"),rows=rows,metrics=metrics,
         scope="Nearest entry, unordered boundaries only. No live switches, intent choices or planner credit."))
    print(metrics)


if __name__=="__main__":
    run()
