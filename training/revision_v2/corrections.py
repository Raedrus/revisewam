"""One-step sensor-only PLACE teacher queries on old-task learner training states.

Replay the teacher's descent state machine on the learner's measured history.
Stop at its first opening or at divergence. No target is dispatched. A query
never supplies a fabricated next state or an outcome. All other data stay sealed.
"""
import argparse
from importlib.util import spec_from_file_location,module_from_spec
import time
import cv2
import torch
import numpy as np
from .contracts import ROOT,HERE,OUT,check,load,digest,publish,DEST
from .registry import scheduled,MANIFEST
from .replay import camera,audit,unpack
from .features import dino,vision,robot,wrist_points
from .control_data import align,views
from .collect import npz

DIR=OUT/"place-queries"
MEASURE=ROOT/"outputs/mini-pilot-v2/held_offset.py"


def teacher_prefix(folder,m):
    from training.rack_skills import execute_place,localize_rack_scene,tip_pose
    spec=spec_from_file_location("training_offset",MEASURE)
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    loc=localize_rack_scene(camera(folder/"start-workspace.png"),camera(folder/"start-wrist.png"),m["q"][0])
    lifted=np.flatnonzero(m["stage"]==1)[0]
    offset=mod.held_offset((None,camera(folder/"lift-wrist.png"),m["q"][lifted]))
    at=np.flatnonzero(m["stage"]==2)
    obs=m["q"][at]
    a=m["targets"][at]
    targets=[]
    lowest=np.inf
    class End(Exception):
        pass
    def observe():
        nonlocal lowest
        t=len(targets)
        if t>=len(obs):
            raise End("no_state")
        q=obs[t]
        tip=tip_pose(q)[0]
        if (t and a[t-1,7]>=.0225) or tip[2]>lowest+.0015 or sum(q[7:])<.016:
            raise End("outside_prefix")
        lowest=min(lowest,tip[2])
        return None,None,q
    def query(u):
        targets.append(u)
        if u[7]>.0225:
            raise End("open")
        if len(targets)>=181:
            raise End("end_descent")
    try:
        execute_place(observe,query,loc["nest_xy"],loc["rack_axis"],offset)
    except End as stop:
        return np.asarray(targets,np.float32).reshape(-1,9),str(stop)
    return np.asarray(targets,np.float32).reshape(-1,9),"complete"


def ask(net,row):
    check(row["role"]=="actor_rollin_fit" and row in scheduled(),"Training role only")
    f=OUT/"slots"/row["slot"]
    m,cmd,info=audit(row,False)
    check(cmd["source"]==info["source"]=="actor" and not info["assistance"],"Invalid roll-in")
    p=DIR/(row["slot"]+".npz")
    rec=dict(slot=row["slot"],source=digest(f/"seal.json"),registry=digest(MANIFEST),
        teacher=digest(ROOT/"training/rack_skills.py"),observer=digest(MEASURE),
        program=digest(HERE/"corrections.py"),asked=0,state="not_reached")
    if 2 in m["stage"]:
        try:
            targets,rec["state"]=teacher_prefix(f,m)
        except ValueError as e:
            rec["state"]="no_continuation"
            rec["reason"]=str(e)
            targets=[]
        n=len(targets)
        if n:
            lo,hi,ids,age,hist,prev=align(m,2)
            check(n<=hi-lo,"Correction overrun")
            frames=unpack(f/"images.npz")["crops"]
            unique,index=np.unique(ids[:n],return_inverse=True)
            desc,spatial=vision(net,views(2,frames[unique]))
            pixel=wrist_points(camera(f/"arrival-wrist.png"))
            q=m["q"][lo:lo+n+1]
            xyz,j,pinv=map(np.stack,zip(*(robot(x) for x in q)))
            chunk=np.zeros((n,8,8),np.float32)
            chunk[:,0,:7]=targets[:,:7]-q[:-1,:7]
            chunk[:,0,7]=targets[:,7]
            mask=np.zeros((n,8),bool)
            mask[:,0]=True
            npz(p,q=q,prev=prev[:n],age=age[:n].astype(np.int16),hist=hist[:n],
                goal=np.array(DEST,np.float32),desc=desc,spatial=spatial,index=index,pixel=pixel,
                xyz=xyz,j=j,pinv=pinv,proposed=targets,chunk=chunk,
                events=np.full((n,8),-100,np.int64),mask=mask)
            rec.update(asked=n,archive=digest(p))
    publish(p.with_suffix(".json"),rec)
    return rec


def read(row):
    check(row["role"]=="actor_rollin_fit","Invalid role")
    p=DIR/(row["slot"]+".json")
    d=load(p)
    check(d["registry"]==digest(MANIFEST) and d["program"]==digest(HERE/"corrections.py")
          and d["source"]==digest(OUT/"slots"/row["slot"]/"seal.json")
          and d["slot"]==row["slot"] and d["teacher"]==digest(ROOT/"training/rack_skills.py")
          and d["observer"]==digest(MEASURE),"Stale correction")
    if not d["asked"]:
        return {}
    check(d["archive"]==digest(p.with_suffix(".npz")),"Correction archive")
    data=unpack(p.with_suffix(".npz"))
    check(data["mask"].sum()==d["asked"] and not data["mask"][:,1:].any()
          and (data["events"]==-100).all(),"Fictional continuation")
    return data


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stop",type=int)
    arg=cli.parse_args()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    net=dino()
    pending=[r for r in scheduled() if r["role"]=="actor_rollin_fit" and r["draw"]<arg.stop
             and not (DIR/(r["slot"]+".json")).exists()]
    limit=time.monotonic()+800
    while pending and time.monotonic()<limit:
        for r in pending.copy():
            if (OUT/"slots"/r["slot"]/"seal.json").is_file():
                d=ask(net,r)
                print(d["slot"],d["asked"],d["state"],flush=True)
                pending.remove(r)
        if pending:
            time.sleep(2)
    check(not pending,"Incomplete roll-in")
