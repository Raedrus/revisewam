"""Held-out transition audit of the frozen actor's recurrent update.

No new fit, execution, selector or endpoint comparison. This diagnostic is
limited to commands sharing an already observed camera exposure. Only the
initial camera feature, first observed state and goal enter the rollout.
"""
import argparse
import torch
import numpy as np
from .contracts import OUT,REPORT,digest,load,check,SKILLS
from .cohorts import locked,path,receipt
from .effects import ARCHIVE
from .study import STUDY,data_for
from .fit import restore
from .control_data import views,align
from .features import dino,vision
from .replay import unpack
from .policy import models
from .rollout import transitions,measured_match
from .component_audit import decode
from .state_consistency import pose
from .targets import weights_digest
from training.world_model.models_v2 import ActionDynamics,PandaFK,B,state


def update(actor,fk,x,u,q,visual):
    """One feedback update after a learned joint prediction, before a new exposure."""
    check(x.shape[1]==83 and visual.shape==(len(x),24) and q.shape==u.shape==(len(x),9),
          "Step contract")
    check((x[:,-1]<2).all(),"No forecast of the next camera exposure")
    entry=x[:,56:62]*actor.pose_scale+actor.pose_mean
    endpoint=x[:,62:64]*actor.pose_scale[:2]+actor.pose_mean[:2]
    ctx=torch.cat((entry,endpoint),1)[:,None,:]
    current=pose(fk,x[:,B:B+9])
    successor=pose(fk,q)
    age=x[:,-1]+1
    b,_=actor.observe(q[:,None],u[:,None],successor[:,None],(successor-current)[:,None],
                      (q-x[:,B:B+9])[:,None],age[:,None],visual[:,None],ctx,
                      x[:,:40].contiguous()[None])
    return state(b[:,0],q,u,age)


@torch.no_grad()
def images(j,rows,examples,net,actor):
    descriptors=[]
    for row,sample in zip(rows,examples,strict=True):
        k=f"step{j}_x"
        if k not in sample:
            continue
        check(row["role"]==("A_valid" if j<2 else "B_old_valid"),"No access to other roles")
        f=OUT/"slots"/row["slot"]
        stamps=load(f/"seal.json")
        for name in ("images.npz","motion.npz"):
            check(stamps[name]==digest(f/name),"Changed input")
        m=unpack(f/"motion.npz")
        lo,hi,ids,age,hist,_=align(m,j)
        arr=sample[k]
        check(np.array_equal(arr[:,-1],age) and np.array_equal(hist[:,-1],arr[:,B:B+9]),"Exposure timing")
        unique,ix=np.unique(ids,return_inverse=True)
        crops=unpack(f/"images.npz")["crops"]
        feat,spatial=vision(net,views(j,crops[unique]))
        z=actor.encode_vision(torch.tensor(feat,device="cuda"),torch.tensor(spatial,device="cuda"))
        descriptors.append(z[ix])
    return torch.cat(descriptors)


def compare(actor,fk,step,d,visual,idx,tolerance,*,feedback):
    x=d.x[idx]
    # The first action is observed for both methods. Later actions are re-decoded.
    u=d.u[idx]
    alive=torch.ones_like(idx,dtype=torch.bool)
    output=[]
    for h in (1,2):
        proposed=step(x,u,d.g[idx])["state"]
        if feedback:
            x=update(actor,fk,x,u,proposed[:,B:B+9],visual[idx])
        else:
            x=proposed
        _,inverse=fk(x[:,B:B+9])
        raw,event=actor.decode(x[:,:B],d.g[idx],inverse)
        from .actuator import imagine
        u=imagine(x[:,B:B+9],raw[:,0])
        decision=2-event[:,0].flip(-1).argmax(-1)
        target=idx+h
        diff=abs(u-d.u[target])
        dispatch=decision!=2
        matched=measured_match(u,d.u[target],tolerance)&dispatch
        maximum=diff[:,:7].amax(1)*1000
        finger=diff[:,7:].amax(1)*1000
        # Never compare an outcome after a prefix that diverged.
        output.append(torch.stack([alive,alive&matched,maximum*alive,finger*alive,
                      (decision==d.event[target])&alive],1).double().sum(0))
        alive=alive&matched&(decision==0)
    return torch.stack(output)


def summarize(counts):
    result=[]
    for j,(n,matched,w,g,e) in enumerate(counts.tolist()):
        result.append(dict(command=j+2,eligible=int(n),matched=int(matched),
                  mean_arm_max_mrad=w/n if n else None,mean_finger_max_mm=g/n if n else None,
                  event_agreement=int(e)))
    return result


@torch.no_grad()
def run(j):
    torch.set_num_threads(1)
    cfg=load(ARCHIVE)["train"]
    schedule=locked("archive")
    actor=models(OUT/"actors"/schedule["description"]["model"])[j]
    role="A_valid" if j<2 else "B_old_valid"
    rows,examples,key=data_for(schedule["rows"],role)
    fk=PandaFK().cuda()
    d=transitions(examples,j)
    visual=images(j,rows,examples,dino(),actor)
    check(len(d)==len(visual),"Frame count")
    # At most three commands per exposure. Exclude early or partial camera intervals.
    candidates=torch.nonzero((d.remaining>=3)&(d.x[:,-1]==0)).flatten()
    ok=(d.x[candidates+1,-1]==1)&(d.x[candidates+2,-1]==2)
    start=candidates[ok]
    entered=(start[:,None]==d.starts[None]).any(1)
    ref=update(actor,fk,d.x[start],d.u[start],d.q[start],visual[start])
    error=(ref[:,:B]-d.x[start+1,:B]).abs()
    check(len(start)>0 and float(error.max())<.001,"Recorded recurrent update not reproducible")
    info={}
    for seed in cfg["seeds"]:
        p=STUDY/str(seed)/f"step{j}.pt"
        step=restore(p,ActionDynamics(j).cuda())
        result={}
        for key_name,idx in (("all",start),("boundary",start[entered])):
            if not len(idx):
                result[key_name]=None
                continue
            result[key_name]={}
            for feedback in (False,True):
                counts=sum(compare(actor,fk,step,d,visual,batch,cfg["match_tolerance"],feedback=feedback)
                           for batch in idx.split(1536))
                result[key_name]["recurrent" if feedback else "original"]=summarize(counts)
        info[str(seed)]=dict(checkpoint=digest(p),**result)
        print(SKILLS[j],seed,{k:[(a["eligible"],a["matched"],a["mean_arm_max_mrad"]) for a in v]
                             for k,v in result["all"].items()},flush=True)
    receipt(REPORT/f"recurrent-audit-{j}.json",dict(architecture="2.0.1",diagnostic_only=True,
         registry=digest(path("archive")),role=role,source=key,skill=SKILLS[j],actor=weights_digest(actor),
         candidate_windows=len(candidates),usable=len(start),boundary=int(entered.sum()),
         max_replay_error=float(error.max()),seeds=info))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("skills",nargs="+",choices=[0,1,2],type=int)
    for j in p.parse_args().skills:
        run(j)
