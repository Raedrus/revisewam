"""Role-scoped sensor extraction for the learned dynamics. No physical evaluator imports."""
from dataclasses import dataclass
from pathlib import Path
import io
import numpy as np
import torch
from .contracts import OUT,REPORT,HERE,ROOT,DEST,check,digest,load,publish,serial,fingers,verify,PickupV2
from .cohorts import locked,path,audit_registration
from .effects import ARCHIVE
from .replay import audit,unpack,camera
from .control_data import align,grasp_goal
from .sensors import tip_pose
from .features import patches,scene_key,DINO_SHA
from .feedback import feedback
from .actuator import imagine

RECORD=np.dtype([("signature","u1",32),("ns","<u8"),("values","<f4",152)])
A=frozenset(("A_fit","A_valid"))
B=frozenset(("B_old_fit","B_old_valid","B_new_fit","B_new_valid"))
CACHE=OUT/"transition-cache"


def binary(x):
    check(x is True or x is False or x is None,"Outcome type")
    return -1 if x is None else int(x)


def certify(issued,pose,raw):
    """The teacher's one-row corrections have no path into this function."""
    with torch.no_grad():
        expected=imagine(torch.from_numpy(pose.copy()),torch.from_numpy(raw.copy())).numpy()
    check(issued.shape==expected.shape and np.allclose(issued,expected,atol=3e-7,rtol=0),
          "Stored target differs from the policy action")
    check(np.isfinite(issued).all(),"Bad action")


def timeline(m,log,j,goal):
    lo,hi,ids,age,hist,prev=align(m,j)
    check(hi<=len(log),"Unobserved policy decision")
    r=log["values"][lo:hi]
    cmd=m["targets"][lo:hi]
    q=m["q"][lo:hi]
    n=len(cmd)
    certify(cmd,q,r[:,:8])
    b=r[:,88:]
    check(b.shape==(n,64) and np.isfinite(b).all(),"Policy state")
    event=2-r[:,64:67][:,::-1].argmax(1)
    check(not np.any(event[:-1]) and event[-1]!=2,"Target after termination")
    check(np.array_equal(q,hist[:,-1]) and np.array_equal(prev[1:],cmd[:-1]),"Misaligned transition")
    x=np.column_stack([b,q,prev,age]).astype(np.float32)
    return dict(x=x,u=cmd.copy(),q1=m["q"][lo+1:hi+1].copy(),e=event.astype(np.int64),
                goal=np.broadcast_to(goal,(n,len(goal))).copy().astype(np.float32))


def sensor_observation(m,info,visual):
    # Completion uses encoder clearance in addition to a blind settled image.
    e=feedback(m,info,visual)
    post=m["q"][-1]
    success=e.seat_given_opening
    if e.opening and (sum(post[7:])<.045 or tip_pose(post)[0][2]<.090):
        success=False
    return np.array([binary(t) for t in (e.lift,e.carry_started,e.arrival,e.opening,success)],np.int64)


def checkpoint(m,crops,t):
    f=np.searchsorted(m["frames"],t)
    check(m["frames"][f]==t and t>=4,"No hand exposure")
    q=m["q"][t-4:t+1]
    tip=tip_pose(q[-1])[0].astype(np.float32)
    return dict(hand=crops[f,2],finger=fingers(q,np.arange(t-4,t+1),t),q=q[-1],tip=tip)


def extract(name,row,actor,net,judge=None):
    role=row["role"]
    check(role in A|B|{"dynamics_intervene"},"Not a dynamics data role")
    upstream=role in A
    intervene=role=="dynamics_intervene"
    check((upstream or intervene)==(judge is None),"Wrong feedback path")
    f=audit_registration(name,row)
    m,cmd,o=audit(row,False)
    check(o["source"]=="actor" and o["actor"]==actor and o["assistance"]==0,"Policy provenance")
    check(("intervention" not in o) or intervene,"Intervention in primary archive")
    check(not upstream or (2 not in m["stage"] and "withdrawal" not in o["boundaries"]),
          "Placement in pickup archive")
    log=np.fromfile(f/"policy.bin",dtype=RECORD)
    check(len(log)==int((m["stage"]<3).sum())+int(o["status"].startswith("abort_")),"Control packet count")
    vis="u"
    if role in B and o["status"]=="withdrawn":
        from .visual_judge import pair
        vis=judge.predict(*pair(f))[0]
    y=sensor_observation(m,o,vis)
    data={}
    crops=unpack(f/"images.npz")["crops"]
    frame=o["boundaries"]
    for j in ((0,1) if upstream else (0,1,2) if intervene else (2,)):
        if j not in m["stage"]:
            continue
        g=grasp_goal(cmd["local"],PickupV2(*cmd["goal"])) if not j else np.array(DEST,np.float32)
        item=timeline(m,log,j,g)
        data.update({f"step{j}_{key}":v for key,v in item.items()})
    if upstream:
        data["transport"]=y[:3]
        data["action"]=PickupV2(*cmd["goal"]).normalized()
        token=patches(net,crops[0,:2]).cpu().numpy()
        data["key"]=scene_key(token)
        data["view"]=token.mean((2,3)).reshape(-1)
    elif not intervene:
        # Return only PLACE inputs, never preparation commands, histories or a label for A.
        data["outcome"]=y[3:] if y[2]==1 else np.full(2,-1,np.int64)
        data["nest"]=crops[0,3]
        if "withdrawal" in frame:
            t=frame["withdrawal"]
            data["exit_hand"]=crops[np.searchsorted(m["frames"],t),2]
            data["exit_q"]=m["q"][t]
            data["exit_tip"]=tip_pose(m["q"][t])[0].astype(np.float32)
        data["withdrew"]=np.array(int(o["status"]=="withdrawn" and
              tip_pose(m["q"][-1])[0][2]>=.09),np.int64)
    else:
        data["anchor"]=np.array(o.get("intervention",{}).get("tick",-1),np.int64)
        data["aligned"]=np.array(load(f/"match.json")["eligible"],bool)
    for key in (("lift","arrival") if upstream else ("arrival",) if role in B else ()):
        if key not in frame:
            continue
        obs=checkpoint(m,crops,frame[key])
        obs["patch"]=patches(net,obs["hand"][None])[0].permute(1,2,0).reshape(16,384).cpu().numpy()
        data.update({key+"_"+k:v for k,v in obs.items()})
    return data


def check_keys(role,data):
    shared={"hand","finger","q","tip","patch"}
    if role in A:
        allowed={"transport","action","key","view"}
        stages=(0,1)
        allowed.update(prefix+"_"+k for prefix in ("lift","arrival") for k in shared)
        check("step0_x" in data,"No grasp trajectory")
    elif role in B:
        allowed={"outcome","nest","exit_hand","exit_q","exit_tip","withdrew"}
        stages=(2,)
        allowed.update("arrival_"+k for k in shared)
    else:
        check(role=="dynamics_intervene","Invalid cache role")
        allowed={"anchor","aligned"}
        stages=(0,1,2)
    allowed.update(f"step{j}_{k}" for j in stages for k in ("x","u","q1","e","goal"))
    check(set(data)<=allowed,"Non-sensor or cross-pool field")
    for j in stages:
        stem=f"step{j}_"
        if stem+"x" not in data:
            check(not any(k.startswith(stem) for k in data),"Partial skill")
            continue
        x,u,nxt,ev,g=[data[stem+k] for k in ("x","u","q1","e","goal")]
        n=len(x)
        check(n>0 and x.shape==(n,83) and u.shape==nxt.shape==(n,9) and
              g.shape==(n,6 if j==0 else 3) and ev.shape==(n,),"Transition dimensions")
        check(np.array_equal(x[1:,64:73],nxt[:-1]) and np.array_equal(x[1:,73:82],u[:-1]),
              "Trajectory shifted or split")


def lineage(name,row):
    files=[HERE/n for n in ("dataset.py","features.py","control_data.py","actuator.py",
                            "sensors.py","feedback.py","replay.py","visual_judge.py")]
    return digest(serial([digest(path(name)),digest(OUT/"slots"/row["slot"]/"seal.json"),
                  DINO_SHA,digest(REPORT/"judge.json"),*[digest(x) for x in files]]))


def cache(name,role,follow=False):
    import time
    from .collect import active
    from .registry import preflight
    from .features import dino
    from .visual_judge import restore
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    data=locked(name)
    check((name=="archive" and role in A|B) or
          (name=="interventions" and role=="dynamics_intervene"),"Illegal archive")
    rows=[r for r in data["rows"] if r["role"]==role]
    check(rows and (follow or all((OUT/"slots"/r["slot"]/"seal.json").exists() for r in rows)),"Role not closed")
    cfg=preflight()
    net=dino() if role in A|B else None
    judge=restore() if role in B else None
    last=0
    for r in rows:
        while follow and not (OUT/"slots"/r["slot"]/"seal.json").is_file():
            active(cfg)
            time.sleep(2)
        p=CACHE/role/(r["slot"]+".npz")
        last+=1
        if p.with_suffix(".json").exists():
            read(name,r)
            continue
        values=extract(name,r,data["description"]["actor"],net,judge)
        check_keys(role,values)
        buf=io.BytesIO()
        np.savez(buf,**values)
        publish(p,buf.getvalue())
        publish(p.with_suffix(".json"),dict(lineage=lineage(name,r),payload=digest(p)))
        if last%14==0 or last==1:
            print(role,last,"/",len(rows),flush=True)
    print(role,len(rows),"extracted",flush=True)


def read(name,row):
    f=CACHE/row["role"]/(row["slot"]+".npz")
    stamp=load(f.with_suffix(".json"))
    check(stamp["lineage"]==lineage(name,row) and stamp["payload"]==digest(f),"Cache version")
    data=unpack(f)
    check_keys(row["role"],data)
    return data


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("roles",nargs="+")
    p.add_argument("--follow",action="store_true")
    args=p.parse_args()
    for role in args.roles:
        cache(args.name,role,args.follow)
