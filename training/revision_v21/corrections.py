"""Training-only, one-step PLACE queries at learner states, never dispatched.

The inherited descent oracle is stopped at its first opening or divergence.
The recovery oracle can be invoked at any measured post-release state. It uses
the actual release anchor and current encoders, never a demonstration clock
or a projected next state. No continuation is invented for a missing state.
"""
from pathlib import Path
import numpy as np
import cv2
from training.revision_v2.contracts import check, digest, load, publish, verify, ROOT, DEST
from training.revision_v2.replay import camera, unpack
from training.revision_v2.collect import npz
from training.revision_v2.control_data import align, views
from training.revision_v2.corrections import teacher_prefix, MEASURE
from training.revision_v2.features import robot, vision, wrist_points, dino
from .contracts import OUT, REPORT, HERE, OLD, once
from .events import OpeningMemory, GAP
from .roles import require_fit, schedule, ROLES
from .recovery import SLOT, check_incident

DIR=OUT/"queries"
PHASES=("descent","switch","response","withdraw","late","recovery")
SOURCES=(HERE/"corrections.py",HERE/"events.py",ROOT/"training/rack_skills.py",MEASURE,
         ROOT/"training/revision_v2/corrections.py",ROOT/"training/revision_v2/features.py")


def causal_bits(q,u):
    check(len(q)==len(u)+1,"One response per command")
    state=OpeningMemory()
    bits=[]
    for t in range(len(u)):
        bits.append(state.opened_once)
        state.step(q[t,7:].sum(dtype=np.float64),u[t,7:].sum(dtype=np.float64),
                   q[t+1,7:].sum(dtype=np.float64))
    return np.array(bits,dtype=np.float32)


def recovery_query(q,anchor,age,ascending):
    """One evaluation of a resumable, sensor-only release/withdrawal teacher."""
    from training.rack_skills import tip_pose, ik_step
    tip=tip_pose(q)[0]
    if (not .008 <= anchor[2] <= .035 or not .004 <= tip[2] <= .135 or
        np.linalg.norm(tip[:2]-anchor[:2])>.012):
        return None
    holding=age<22 and not ascending and tip[2] <= anchor[2]+.002
    goal=anchor.copy()
    if not holding:
        goal[2]=.115
    # A finish decision is made here and only from this pre-command state.
    finish=bool(not holding and np.linalg.norm(tip-goal)<=.005 and q[7:].sum()>=GAP)
    if finish:
        action=np.r_[q[:7],.04,.04].astype(np.float32)
    else:
        action=ik_step(q,goal,DEST[2],.040,max_dq=.020 if holding else .080)
    phase=5 if q[7:].sum()<GAP else 2 if holding else 3 if tip[2]<.075 else 4
    return action,int(finish),phase


def labels(q,u,prefix):
    from training.rack_skills import tip_pose
    n=len(u)
    check(len(prefix)<=n,"Teacher needs actual pre-action states")
    proposed=np.zeros((n,9),np.float32)
    events=np.full((n,8),-100,np.int64)
    phase=np.full(n,-1,np.int8)
    mem=OpeningMemory()
    anchor=None
    rising=False
    done=False
    prefix_len=0
    for t in range(n):
        # Only commands and measurements strictly through the state at t.
        if t:
            i=t-1
            request=mem.step(q[i,7:].sum(dtype=np.float64),u[i,7:].sum(dtype=np.float64),
                             q[t,7:].sum(dtype=np.float64))
            if request and anchor is None:
                anchor=tip_pose(q[i])[0].copy()
                onset=i
        if mem.opened_once and not done:
            rising |= bool(tip_pose(q[t])[0][2] > anchor[2]+.002)
            answer=recovery_query(q[t],anchor,t-onset,rising)
            if answer is not None:
                proposed[t],events[t,0],phase[t]=answer
                done=events[t,0]==1
        elif not mem.opened_once and t<len(prefix):
            proposed[t]=prefix[t]
            phase[t]=int(prefix[t,7]>=.0225)
            # As in the original prefix, the descent query has no termination label.
            prefix_len+=1
    check(np.all(phase[:prefix_len]<2) and np.all((phase[prefix_len:]<0)|(phase[prefix_len:]>=2)),
          "Noncausal prefix")
    mask=np.zeros((n,8),bool)
    mask[:,0]=phase>=0
    chunk=np.zeros((n,8,8),np.float32)
    chunk[:,0,:7]=proposed[:,:7]-q[:-1,:7]
    chunk[:,0,7]=proposed[:,7]
    chunk[~mask]=0.
    return dict(phase=phase,chunk=chunk,events=events,mask=mask,proposed=proposed,
                opened=causal_bits(q,u))


def ask(net,row,instrument):
    require_fit(row)
    slot=row["slot"]
    f=OUT/"slots"/slot
    p=DIR/(slot+".npz")
    rec=dict(slot=slot,queried=0,phases=[0]*len(PHASES),instrument=digest(REPORT/"instrument.json"),
             code={str(k.relative_to(ROOT)):digest(k) for k in SOURCES})
    if slot==SLOT:
        check(instrument==check_incident()["interrupted"],"Lost prefix mismatch")
        return dict(rec,state="interrupted_before_place")
    check(instrument["slot"]==slot and instrument["seal"]==digest(f/"seal.json"),"Stale roll-in")
    rec["source"]=instrument["seal"]
    seal=load(f/"seal.json")
    verify(f,{k:v for k,v in seal.items() if k!="sensors.mkv"})
    info=load(f/"outcome.json")
    check(info["source"]=="actor" and not info["assistance"],"Assisted state")
    m=unpack(f/"motion.npz")
    if not (m["stage"]==2).any():
        return dict(rec,state="no_place")
    try:
        prefix,state=teacher_prefix(f,m)
    except ValueError as e:
        state="localization_failure_"+str(e)
        prefix=[]
    lo,hi,ids,age,hist,prev=align(m,2)
    q,u=m["q"][lo:hi+1],m["targets"][lo:hi]
    target=labels(q,u,prefix)
    count=int(target["mask"].sum())
    if not count:
        return dict(rec,state=state)
    crops=unpack(f/"images.npz")["crops"]
    unique,index=np.unique(ids,return_inverse=True)
    desc,spatial=vision(net,views(2,crops[unique]))
    pixel=wrist_points(camera(f/"arrival-wrist.png"))
    xyz,j,pinv=map(np.stack,zip(*(robot(x) for x in q)))
    npz(p,q=q,prev=prev,age=age.astype(np.int16),hist=hist,goal=np.array(DEST,np.float32),
        desc=desc,spatial=spatial,index=index,pixel=pixel,xyz=xyz,j=j,pinv=pinv,**target)
    return dict(rec,queried=count,state=state,archive=digest(p),
        phases=[int((target["phase"]==i).sum()) for i in range(len(PHASES))],
        finish=int((target["events"]==1).sum()))


def read(row,full):
    require_fit(row)
    p=DIR/(row["slot"]+".npz")
    rec=load(p.with_suffix(".json"))
    check(rec["instrument"]==digest(REPORT/"instrument.json") and rec["slot"]==row["slot"] and
          rec["code"]=={str(k.relative_to(ROOT)):digest(k) for k in SOURCES},"Changed queries")
    if not rec["queried"]:
        return {}
    check(rec["archive"]==digest(p),"Updated teacher data")
    x=unpack(p)
    check(not x["mask"][:,1:].any() and (x["events"][:,1:]==-100).all() and
          int(x["mask"].sum())==rec["queried"] and np.all(x["opened"][x["phase"]>=2]==1),
          "Future or premature labels")
    if not full:
        x["mask"][x["phase"]>=2]=False
        x["phase"][x["phase"]>=2]=-1
        x["events"][:]=-100
        x["chunk"][~x["mask"]]=0.
    return x if x["mask"].any() else {}


def main():
    cv2.setNumThreads(1)
    rows=schedule(ROLES[0])
    index={e["slot"]:e for e in load(REPORT/"instrument.json")["attempts"]}
    net=dino()
    answers={}
    counts={k:np.zeros(len(PHASES),int) for k in ("IO","OI")}
    for row in rows:
        slot=row["slot"]
        f=DIR/(slot+".json")
        if not f.exists():
            publish(f,ask(net,row,index[slot]))
        rec=load(f)
        read(row,True)
        answers[slot]=digest(f)
        counts[row["layout"]]+=rec["phases"]
        print(slot,rec["state"],rec["phases"],flush=True)
    receipt=dict(answers=answers,counts={k:v.tolist() for k,v in counts.items()},phases=list(PHASES),
                 supported=all(int(v[2:].sum())>0 for v in counts.values()))
    once(REPORT/"queries.json",receipt)
    print(receipt["counts"],flush=True)
    check(receipt["supported"],"Insufficient coverage")


if __name__=="__main__":
    main()
