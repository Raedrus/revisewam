"""Offline one-transition attribution with a frozen decoder and real sensor targets.

Substitutions below are diagnostic. No late observations enter a live controller
and no measured handoff is injected into the pre-contact planner.
"""
import numpy as np
import torch
from .contracts import REPORT,check,digest,load
from .cohorts import locked,receipt,path
from .effects import ARCHIVE
from .compact import COMPACT,validate as compact_folder
from .study import STUDY,data_for
from .bundle import load_core
from .rollout import transitions,measured_match
from .actuator import imagine
from .state_consistency import project
from training.world_model.models_v2 import B


def decode(branch,b,q,g):
    _,inverse=branch.fk(q)
    action,event=branch.actor.decode(b,g,inverse)
    return imagine(q,action[:,0]),2-event[:,0].flip(-1).argmax(-1)


@torch.no_grad()
def substitute(branch,d,idx,tolerance):
    check(bool((d.remaining[idx]>1).all()),"No next command within skill")
    pred=branch.step(d.x[idx],d.u[idx],d.g[idx])["state"]
    true=d.x[idx+1]
    check(torch.equal(true[:,B:B+9],d.q[idx]),"Incorrect feedback time")
    consistent=project(branch.actor,branch.fk,d.x[idx],d.u[idx],pred)
    ref=project(branch.actor,branch.fk,d.x[idx],d.u[idx],true)
    check(float((ref[:,40:B]-true[:,40:B]).abs().max())<.0005,"Incorrect reconstruction")
    def mix(left,right):
        return torch.cat([left[:,:40],right[:,40:]],-1)
    designs={"observed":(true,true),"predicted":(pred,pred),
             "restore_joints":(pred,true),"restore_embedding":(true,pred),
             "restore_recurrent_only":(mix(true,pred),pred),
             "restore_structured_only":(mix(pred,true),pred),
             "consistency_check":(consistent,consistent)}
    result={}
    for name,(b,q) in designs.items():
        u,event=decode(branch,b[:,:B],q[:,B:B+9],d.g[idx+1])
        error=(u-d.u[idx+1]).abs()
        match=measured_match(u,d.u[idx+1],tolerance)
        same=event==d.event[idx+1]
        arm=error[:,:7].amax(1)
        finger=error[:,7:].amax(1)
        result[name]=torch.stack([arm*1000,finger*1000,same.float(),match.float(),
                      ((event!=2)&match).float()],-1)
    return result


def reduce_error(x):
    return dict(n=len(x),mean_arm_max_mrad=float(x[:,0].mean()),p95_arm_max_mrad=float(np.quantile(x[:,0],.95)),
          mean_finger_max_mm=float(x[:,1].mean()),events=int(x[:,2].sum()),
          target_matches=int(x[:,3].sum()),dispatched_matches=int(x[:,4].sum()))


def evaluate(branch,d,tolerance):
    eligible=torch.nonzero(d.remaining>1).flatten()
    start=(eligible[:,None]==d.starts[None,:]).any(1).cpu().numpy()
    groups=[substitute(branch,d,i,tolerance) for i in eligible.split(2048)]
    check(groups,"No available next decisions")
    arrays={k:torch.cat([r[k] for r in groups]).cpu().numpy() for k in groups[0]}
    return {section:{k:reduce_error(x[idx]) if idx.any() else None for k,x in arrays.items()}
            for section,idx in (("all",np.ones(len(start),bool)),("boundary",start))}


def run():
    torch.set_num_threads(1)
    cfg=load(ARCHIVE)["train"]
    samples=locked("archive")["rows"]
    tol=cfg["match_tolerance"]
    _,up,_=data_for(samples,"A_valid")
    _,down,_=data_for(samples,"B_old_valid")
    data=[transitions(up if j<2 else down,j) for j in range(3)]
    res={}
    for seed in cfg["seeds"]:
        m,_,meta=load_core(compact_folder(seed),"cuda")
        stages={}
        for j,branch in enumerate((m["base"].grasp,m["base"].carry,m["score"].place)):
            stages[str(j)]=evaluate(branch,data[j],tol)
            print(seed,j,[(k,round(v["mean_arm_max_mrad"],5),v["dispatched_matches"])
                          for k,v in stages[str(j)]["all"].items()])
        res[str(seed)]=dict(stages=stages,signature=meta["signature"])
    receipt(REPORT/"second-command.json",dict(seeds=res,registry=digest(path("archive")),
             tolerance=tol,diagnostic_only=True))


if __name__=="__main__":
    run()
