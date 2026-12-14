"""Audit observation coverage in local imagination. No parameter update or off-policy target."""
import itertools
import numpy as np
import torch
from .contracts import REPORT,check,load,digest
from .cohorts import receipt,path,locked
from .rollout import transitions,measured_match
from .compact import COMPACT,validate as compact_folder
from .study import STUDY,data_for
from .effects import ARCHIVE
from .bundle import load_core
from .actuator import imagine
from training.world_model.models_v2 import B,H


def separation(rows,data,tolerance):
    """When do the actual commands differ across goals within a reset family?"""
    groups={}
    for r,d in zip(rows,data):
        key=(r["group"],r["repeat"])
        groups.setdefault(key,{})[tuple(r["goal"])]=d["step0_u"]
    result=[]
    for cases in groups.values():
        for (a,u),(b,v) in itertools.combinations(cases.items(),2):
            n=min(len(u),len(v))
            gap=np.abs(u[:n]-v[:n])
            diff=(gap[:,:7].max(-1)>tolerance[0])|(gap[:,7:].max(-1)>tolerance[1])
            ix=np.flatnonzero(diff)
            result.append(dict(a=list(a),b=list(b),first=int(ix[0]+1) if len(ix) else None))
    return dict(pairs=len(result),first_command=sum(x["first"]==1 for x in result),
            within_horizon=sum(x["first"] is not None and x["first"]<=H for x in result),
            identical=sum(x["first"] is None for x in result))


@torch.no_grad()
def horizon(part,d,idx,tol):
    x=d.x[idx]
    alive=torch.ones(len(idx),dtype=torch.bool,device=x.device)
    results=[]
    for h in range(H):
        entered=(d.remaining[idx]>h)
        i=idx+torch.minimum(torch.full_like(idx,h),d.remaining[idx]-1)
        q=x[:,B:B+9]
        _,pinv=part.fk(q)
        a,e=part.actor.decode(x[:,:B],d.g[i],pinv)
        u=imagine(q,a[:,0])
        decision=2-e[:,0].flip(-1).argmax(-1)
        usable=alive&entered&(decision!=2)
        agree=usable&measured_match(u,d.u[i],tol)
        y=part.step(x,u,d.g[i])["state"]
        errors=(y[:,B:B+7]-d.q[i,:7]).abs().mean(-1)*1000
        discrepancy=(u[:,:7]-d.u[i,:7]).abs().amax(-1)*1000
        results.append([entered.sum(),usable.sum(),agree.sum(),discrepancy[usable].sum(),errors[agree].sum()])
        x=y
        alive=agree&(decision==0)
    return np.asarray([[float(v) for v in row] for row in results])


def aggregate(summary):
    return [dict(h=i+1,actual=int(n),eligible_before_command=int(valid),matched=int(m),
            fraction=m/n if n else None,command_max_mrad=d/valid if valid else None,
            matched_arm_mae_mrad=e/m if m else None)
            for i,(n,valid,m,d,e) in enumerate(summary)]


def run():
    torch.set_num_threads(1)
    rows=locked("archive")["rows"]
    cfg=load(ARCHIVE)["train"]
    tol=cfg["match_tolerance"]
    a,up,_=data_for(rows,"A_valid")
    _,down,_=data_for(rows,"B_old_valid")
    data=[transitions(up if j<2 else down,j) for j in range(3)]
    report={}
    for seed in cfg["seeds"]:
        m,b,meta=load_core(compact_folder(seed),"cuda")
        summary={}
        for j,part in enumerate((m["base"].grasp,m["base"].carry,m["score"].place)):
            d=data[j]
            all_idx=torch.arange(len(d),device=d.x.device)
            windows=sum(horizon(part,d,k,tol) for k in all_idx.split(2048))
            first=horizon(part,d,d.starts,tol)
            summary[str(j)]=dict(all_windows=aggregate(windows),boundary=aggregate(first))
        report[str(seed)]=dict(hash=meta["signature"],traces=summary)
    receipt(REPORT/"prefix-audit.json",dict(registry=digest(path("archive")),
            sensor_goals=separation(a,up,tol),tolerance=tol,seeds=report))
    print("Horizon audit complete")


if __name__=="__main__":
    run()
