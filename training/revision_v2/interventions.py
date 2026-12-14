"""Matched action effects on disjoint executions, with command-blind and persistence baselines."""
from collections import defaultdict
import numpy as np
import torch
from training.world_model.models_v2 import ActionDynamics,PandaFK
from .contracts import DEST,REPORT,check,load,digest
from .cohorts import locked,path,receipt
from .effects import ARCHIVE
from .compact import COMPACT,validate as compact_folder
from .study import STUDY,data_for
from .bundle import load_core
from .fit import restore
from .dataset import read
from .sensors import tip_pose


def physical_vector(q):
    # Derived entirely from current encoder measurements.
    pose=tip_pose(q)[0]
    return np.r_[q[:7],pose,q[7:].sum()]


def contrast(a,b,which,cfg):
    err=np.abs(a-b)
    return dict(arm_mrad=float(err[:7].mean()*1000),tip_mm=float(np.linalg.norm(err[7:10])*1000),
        gap_mm=float(err[10]*1000),joint_mrad=float(err[which]*1000),
        direction=bool(np.sign(a[which])==np.sign(b[which])) if abs(a[which])>1e-6 else None)


def eligible(ref,current,cfg):
    delta=abs(ref-current)
    return bool(delta[:7].max()<=cfg["max_entry_joint_difference_rad"] and
        np.linalg.norm(delta[7:10])*1000<=cfg["max_entry_tip_difference_mm"] and
        delta[-1]*1000<=cfg["max_entry_gap_difference_mm"])


def predict(net,x,u,g):
    out=net(x,u,g)
    joints=torch.cat((out["state"][:,64:71],out["tip"],out["gap"][:,None]),1)
    return joints[0].cpu().numpy(),out["state"][0,:64].cpu().numpy()


def end_prediction(bundle,j,x,g,trial):
    base,score=bundle["base"],bundle["score"]
    step=trial["tick"]
    def change(h,a):
        if h==step:
            a=a.clone()
            a[:,trial["joint"]]+=trial["delta"]
        return a
    roll=(base.grasp,base.carry,score.place)[j](x,g,intervention=change)
    if roll["aborted"].item() or not roll["mask"][0,step]:
        return None
    f=roll["features"]
    if j==0:
        end=base.lift_units(base.enter(torch.cat([f,x.new_tensor(DEST)[None]],-1))[:,-4:])
    elif j==1:
        end=base.arrival_units(base.arrive(f)[:,-4:])
    else:
        end=score.endpoint_units(score.auxiliary(score.terminal(f))[:,:4])
        start=tip_pose(x[0,64:73].cpu().numpy())[0]
        end[:,:3]+=end.new_tensor(start)
    return end[0].cpu().numpy()


def trial(row,data,models,blind,support):
    j=row["stage"]
    k=f"step{j}_"
    t=row["tick"]
    u=data.get(k+"u")
    if u is None or len(u)<=t or int(data["anchor"])<0:
        return None
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device="cuda")[None]
    x=data[k+"x"][t]
    q=x[64:73]
    command=u[t]
    g=tensor(data[k+"goal"][t])
    step=(models["base"].grasp,models["base"].carry,models["score"].place)[j].step
    lower,upper=support
    diff=command[row["joint"]]-q[row["joint"]]
    p,h=predict(step,tensor(x),tensor(command),g)
    b,hb=predict(blind,tensor(x),tensor(command),g)
    embedding=None
    if t+1<len(u):
        embedding=dict(next=data[k+"x"][t+1,:64],prediction=h,reference=hb,before=x[:64])
    return dict(before=physical_vector(q),next=physical_vector(data[k+"q1"][t]),
        after=physical_vector(data[k+"q1"][-1])[7:],
        prediction=p,reference=b,embedding=embedding,
        endpoint=end_prediction(models,j,tensor(data[k+"x"][0]),g,row),
        matched=bool(data["aligned"]),applied=float(diff),supported=bool(lower<=diff<=upper))


def paired(items,config,stage):
    base=items[0.]
    outcomes=[]
    for delta in sorted(items):
        if delta==0:
            continue
        tr=items[delta]
        if tr is None or base is None:
            outcomes.append(dict(requested=delta,status="not_reached"))
            continue
        valid=all(x["matched"] for x in (base,tr)) and eligible(base["before"],tr["before"],config)
        actual=tr["next"]-base["next"]
        change=tr["applied"]-base["applied"]
        supported=tr["supported"] and base["supported"]
        status=("unmatched" if not valid else "out_of_support" if not supported else
                "unrealized" if abs(change)<1e-5 or change*delta<=0 else "ok")
        detail=dict(requested=delta,applied=change,status=status,observed_mrad=float(actual[config["joint"]]*1000))
        for key,label in (("prediction","action"),("reference","blind"),("before","persistence")):
            diff=tr[key]-base[key]
            detail[label]=contrast(actual,diff,config["joint"],config)
            a,b=tr.get("embedding"),base.get("embedding")
            if a is not None and b is not None:
                err=(a[key]-b[key])-(a["next"]-b["next"])
                detail[label]["embedding_mse"]=float(np.mean(err**2))
        if tr["endpoint"] is not None and base["endpoint"] is not None:
            measured=tr["after"]-base["after"]
            predicted=tr["endpoint"]-base["endpoint"]
            detail["endpoint"]=dict(actual_mm=(1000*measured).tolist(),predicted_mm=(1000*predicted).tolist(),
                    error_mm=(1000*np.abs(measured-predicted)).tolist())
        outcomes.append(detail)
    return outcomes


def summary(rows,config):
    d={}
    for j in range(3):
        raw=[r for r in rows if r["stage"]==j]
        valid=[r for r in raw if r["status"]=="ok"]
        count=len({r["draw"] for r in valid})
        result=dict(groups=count,eligible_pairs=len(valid),total=len(raw),supported=count>=config["min_effective_groups"])
        for kind in ("action","blind","persistence"):
            metrics={}
            for field in ("arm_mrad","tip_mm","gap_mm","joint_mrad","direction","embedding_mse"):
                values=[v[kind][field] for v in valid if v[kind].get(field) is not None]
                metrics[field]=float(np.mean(values)) if values else None
                metrics[field+"_n"]=len(values)
            result[kind]=metrics
        d[str(j)]=result
    return d


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    from .recovered_cache import evidence,INTERRUPTED
    data=evidence()
    cfg=load(ARCHIVE)
    c=cfg["intervention"]
    examples=[(row,None if row["slot"] in INTERRUPTED else read("interventions",row)) for row in data["rows"]]
    missing={(r["draw"],r["stage"],r["delta"]) for r,v in examples if v is None}
    groups=locked("archive")["rows"]
    fit={k:data_for(groups,k)[1] for k in ("A_fit","B_old_fit")}
    bounds=[]
    for j in range(3):
        prefix=f"step{j}_"
        q=c["joint"]
        delta=np.concatenate([x[prefix+"u"][:,q]-x[prefix+"x"][:,64+q]
                       for x in fit["A_fit" if j<2 else "B_old_fit"] if prefix+"x" in x])
        bounds.append([float(delta.min()),float(delta.max())])
    seeds={}
    for seed in cfg["train"]["seeds"]:
        folder=STUDY/str(seed)
        modules,_,record=load_core(compact_folder(seed),"cuda")
        check(record["actor"]==data["description"]["actor"],"Different motor policies")
        blind=[restore(folder/f"blind{j}.pt",ActionDynamics(j).cuda()) for j in range(3)]
        panels=defaultdict(dict)
        for r,payload in examples:
            j=r["stage"]
            panels[r["draw"],j][r["delta"]]=trial(r,payload,modules,blind[j],bounds[j]) if payload is not None else None
        rows=[]
        for (i,j),items in sorted(panels.items()):
            check(len(items)==3,"Missing intervention")
            for result in paired(items,c,j):
                if (i,j,0.) in missing or (i,j,result["requested"]) in missing:
                    check(result["status"]=="not_reached","Unexpected observation for a missing action")
                    result["status"]="infrastructure_fault"
                rows.append(dict(draw=i,stage=j,**result))
        seeds[str(seed)]=dict(model=record["signature"],rows=rows,summary=summary(rows,c))
        print(seed,seeds[str(seed)]["summary"],flush=True)
    receipt(REPORT/"action-effects.json",dict(registry=digest(path("interventions")),
          archive=digest(path("archive")),bounds=bounds,seeds=seeds,attempts=len(examples),
          sealed=len(examples)-len(missing),missing=sorted(INTERRUPTED),
          observations=digest(REPORT/"intervention-inputs.json")))


if __name__=="__main__":
    run()
