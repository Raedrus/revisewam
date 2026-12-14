"""Post hoc frozen model analysis within one observed frame. No policy re-fit or dispatch."""
import argparse
import torch
import numpy as np
from .contracts import OUT,REPORT,digest,load,check,SKILLS
from .cohorts import locked,path,receipt
from .effects import ARCHIVE
from .study import STUDY,data_for
from .fit import restore
from .features import dino
from .policy import models
from .rollout import transitions,measured_match
from .feedback_roll import images,update
from .actuator import imagine
from .targets import weights_digest
from .state_consistency import project
from training.world_model.models_v2 import ActionDynamics,PandaFK,B,STATE

MODES=("original","structural","recurrent","blind_recurrent","static_recurrent")


def simulate(actor,fk,dyn,mode,x,visual,goal):
    """Decode all actions before accessing the withheld successors or command sequence."""
    check(mode in MODES and bool((x[:,-1]==0).all()),"Must start on exposure")
    check(x.shape[1]==STATE and visual.shape==(len(x),24),"Initial observation")
    check((dyn is None)==(mode=="static_recurrent"),"Unexpected step model")
    if dyn is not None:
        check(bool(dyn.command_use.item())==(mode!="blind_recurrent"),"Wrong command control")
    alive=torch.ones(len(x),dtype=torch.bool,device=x.device)
    results=[]
    for i in range(3):
        q=x[:,B:B+9]
        _,pinv=fk(q)
        raw,logits=actor.decode(x[:,:B],goal,pinv)
        decision=2-logits[:,0].flip(-1).argmax(-1)
        u=imagine(q,raw[:,0])
        valid=alive&(decision!=2)
        sub=dyn(x,u,goal)["state"] if dyn is not None else x
        next_q=sub[:,B:B+9]
        results.append((u,valid,decision,next_q))
        alive=alive&(decision==0)
        if i==2:
            break
        if mode=="original":
            x=sub
        elif mode=="structural":
            x=project(actor,fk,x,u,sub)
        else:
            x=update(actor,fk,x,u,next_q,visual)
    return tuple(torch.stack(x,1) for x in zip(*results))


def reduce_trace(out,d,idx,tol):
    u,valid,event,q=out
    results=[]
    alive=torch.ones_like(idx,dtype=torch.bool)
    for i in range(3):
        k=idx+i
        match=alive&valid[:,i]&measured_match(u[:,i],d.u[k],tol)
        equal_event=event[:,i]==d.event[k]
        arm_delta=(u[:,i,:7]-d.u[k,:7]).abs().amax(-1)*1000
        finger_delta=(u[:,i,7:]-d.u[k,7:]).abs().amax(-1)*1000
        joint_delta=(q[:,i,:7]-d.q[k,:7]).abs().mean(-1)*1000
        results.append(torch.stack([alive,match,match&equal_event,arm_delta*alive*valid[:,i],
            finger_delta*alive*valid[:,i],joint_delta*match,alive&valid[:,i]],-1).double())
        alive=match&equal_event&(event[:,i]==0)
    return torch.stack(results,1)


def panel(traces):
    result=[]
    for j,(n,m,e,a,b,q,valid) in enumerate(traces.sum(0).tolist()):
        result.append(dict(row=j+1,eligible=int(n),matches=int(m),matched_with_event=int(e),
                    dispatched=int(valid),arm_max_mrad=a/valid if valid else None,
                    finger_max_mm=b/valid if valid else None,joint_mrad=q/m if m else None))
    return result


@torch.no_grad()
def run(j):
    torch.set_num_threads(1)
    cfg=load(ARCHIVE)["train"]
    schedule=locked("archive")
    actor=models(OUT/"actors"/schedule["description"]["model"])[j]
    fk=PandaFK().cuda()
    role="A_valid" if j<2 else "B_old_valid"
    rows,samples,key=data_for(schedule["rows"],role)
    d=transitions(samples,j)
    visual=images(j,rows,samples,dino(),actor)
    owners=[r["group"] for r,x in zip(rows,samples,strict=True) if f"step{j}_x" in x]
    cand=torch.nonzero((d.remaining>=3)&(d.x[:,-1]==0)).flatten()
    keep=cand[(d.x[cand+1,-1]==1)&(d.x[cand+2,-1]==2)]
    start=(keep[:,None]==d.starts).any(1)
    labels=np.array(owners)[torch.searchsorted(d.starts,keep,right=True).cpu().numpy()-1]
    assigned=[(k,torch.as_tensor(labels==k,device=keep.device)) for k in sorted(set(owners))]
    groups={}
    for seed in cfg["seeds"]:
        folder=STUDY/str(seed)
        a,b=[restore(folder/f"{kind}{j}.pt",ActionDynamics(j).cuda()) for kind in ("step","blind")]
        results={}
        for mode in MODES:
            dyn={"blind_recurrent":b,"static_recurrent":None}.get(mode,a)
            arrays=[]
            for idx in keep.split(1536):
                out=simulate(actor,fk,dyn,mode,d.x[idx],visual[idx],d.g[idx])
                arrays.append(reduce_trace(out,d,idx,cfg["match_tolerance"]))
            z=torch.cat(arrays)
            results[mode]=dict(all=panel(z),boundary=panel(z[start]),
                  by_group={k:panel(z[mask]) for k,mask in assigned})
        totals=[(k,[v["matches"] for v in m["all"]]) for k,m in results.items()]
        print(SKILLS[j],seed,totals,flush=True)
        groups[str(seed)]=dict(action=weights_digest(a),blind=weights_digest(b),modes=results)
    receipt(REPORT/f"window-audit-{j}.json",dict(registered_planning_result=False,
        evidence="exploratory within-exposure diagnostic",role=role,source=key,skill=SKILLS[j],
        actor=weights_digest(actor),seeds=groups,registry=digest(path("archive")),candidate_windows=len(cand),
        usable=len(keep),boundary=int(start.sum()),groups=len(assigned),tolerance=cfg["match_tolerance"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("skills",nargs="+",choices=[0,1,2],type=int)
    for j in p.parse_args().skills:
        run(j)
