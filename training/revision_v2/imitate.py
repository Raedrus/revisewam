"""Fit task-conditioned actors exclusively on the demonstration partition."""
import argparse
import io
import time
import torch
import numpy as np
from torch.nn import functional as F
from .contracts import (OUT,ROOT,HERE,SKILLS,HORIZON,check,serial,digest,load,publish)
from .registry import PLAN,MANIFEST,scheduled
from .actors import SkillActor
from .precompute import cached,CACHE


def assemble(episodes,device):
    # One sequence per episode. Padding never contributes a label or recurrence prefix.
    n=len(episodes)
    longest=max(len(e["age"]) for e in episodes)
    batch={}
    for k in ("goal","pixel"):
        batch[k]=np.stack([e[k] for e in episodes])
    for k in ("spatial","desc"):
        batch[k]=np.concatenate([e[k] for e in episodes])
    shift=0
    for i,e in enumerate(episodes):
        size=len(e["age"])
        x={k:e[k][:size] for k in ("q","prev","xyz","pinv","age","mask","chunk","events","j")}
        x["velocity"]=np.diff(e["xyz"][:-1],axis=0,prepend=e["xyz"][:1])
        x["dq"]=e["hist"][:,-1]-e["hist"][:,-2]
        x["idx"]=e["index"]+shift
        shift+=len(e["desc"])
        for k,v in x.items():
            if k not in batch:
                batch[k]=np.zeros((n,longest,*v.shape[1:]),dtype=v.dtype)
            batch[k][i,:size]=v
    return {k:torch.from_numpy(v).to(device) for k,v in batch.items()}


def perturb(x,scale):
    """Local feedback regularization, never recorded as physical actions or evidence.

    Preserve each absolute demonstration target in a synthetically perturbed
    neighborhood of its measured state. Include correlated offsets over time.
    """
    n,t=x["q"].shape[:2]
    q=x["q"]
    volume=torch.rand(n,1,1,device=q.device)
    std=q.new_tensor([.003,.003,.003,.012,.012,.025])*scale
    noise=torch.randn(n,6,max(3,t//20),device=q.device)
    delta=F.interpolate(noise,t,mode="linear",align_corners=False).transpose(1,2)
    delta=delta*std*volume
    delta[:,0]=0.
    dq=(x["pinv"]@delta.unsqueeze(-1)).squeeze(-1).clamp(-.05,.05)
    delta=(x["j"]@dq.unsqueeze(-1)).squeeze(-1)
    x["q"][...,:7]+=dq
    x["xyz"]+=delta
    x["velocity"][:,1:]+=delta[:,1:]-delta[:,:-1]
    x["dq"][:,1:,:7]+=dq[:,1:]-dq[:,:-1]
    x["prev"][:,1:,:7]+=dq[:,:-1]*torch.rand(n,1,1,device=q.device)
    x["chunk"][...,:7]-=dq.unsqueeze(-2)


def mini(data,idx,training,noise=0.):
    x={k:v[idx] for k,v in data.items() if k not in ("desc","spatial")}
    flat=x["idx"].flatten()
    # Use just the unique encoder frames for each batch, including boundary exposures.
    unique,ix=torch.unique(flat,return_inverse=True)
    x["idx"]=ix.view_as(x["idx"])
    x["desc"]=data["desc"][unique]
    x["spatial"]=data["spatial"][unique]
    if training:
        if noise:
            perturb(x,noise)
        # Real camera exposure remains identical for a reused frame.
        x["desc"]=x["desc"]+torch.randn_like(x["desc"])*.04
        x["prev"]=x["prev"]+torch.randn_like(x["prev"])*.00020
        x["dq"]=x["dq"]+torch.randn_like(x["dq"])*.00005
        x["velocity"]=x["velocity"]+torch.randn_like(x["velocity"])*.00005
    return x


def averaged(loss,weights):
    return ((loss*weights).sum((1,2))/weights.sum((1,2)).clamp_min(1.)).mean()


def objective(model,x,one=False):
    a,logits=model(x)
    w=a.new_tensor([1.,.5,.3,.2,.15,.1,.08,.05])
    if one:
        w[1:]=0
    mask=x["mask"]*w
    err=a-x["chunk"]
    da=err[...,:7]
    dg=err[...,7]
    dt=da@x["j"].transpose(-1,-2)
    def robust(y):
        return F.smooth_l1_loss(y,torch.zeros_like(y),reduction="none",beta=.1)
    # Joint imitation plus first-order tip motion and jaw precision.
    task=robust(dt/model.action_scale[:6]).mean(-1)
    arm=robust(da/.05).mean(-1)
    jaw=robust(dg/.020)
    evt=F.cross_entropy(logits.flatten(0,-2),x["events"].flatten(),
                        weight=logits.new_tensor([1.,60.,1.]),reduction="none").reshape_as(dg)
    components=torch.stack([averaged(z,mask) for z in (arm,task,jaw,evt)])
    return (components*components.new_tensor([1.,1.,.7,.04])).sum(),components.detach()


@torch.no_grad()
def metrics(model,data):
    x=mini(data,torch.arange(len(data["goal"]),device=data["goal"].device),False)
    pred,evt=model(x)
    err=pred[:,:,0,:]-x["chunk"][:,:,0]
    valid=x["mask"][:,:,0]
    end=(evt[:,:,0].argmax(-1)==1)&valid
    n=valid.sum(1)
    first=torch.where(end,torch.arange(valid.shape[1],device=n.device),4096).min(1).values+1
    dp=err[...,:7].unsqueeze(-2)@x["j"].transpose(-1,-2)
    return dict(n=len(n),mae_arm_mrad=1000*float(err[...,:7][valid].abs().mean()),
                mae_jaw_mm=1000*float(err[...,7][valid].abs().mean()),
                mae_tip_mm=1000*float(dp[...,0,:3][valid].abs().mean()),
                finish=int((first<=n).sum()),early=int((first<n-6).sum()),missing=int((first>n).sum()))


def train(name,skill,rows,steps,bsize,seed,one,noise):
    run=OUT/"actors"/name
    torch.manual_seed(seed+skill)
    episodes=[cached(r,skill) for r in rows]
    episodes=[e for e in episodes if e]
    check(len(episodes)>=10,"Thin fit cohort")
    policy=SkillActor(skill)
    policy.calibrate(episodes)
    policy.cuda()
    n=len(episodes)
    data=assemble(episodes,"cuda")
    del episodes
    optimizer=torch.optim.AdamW(policy.parameters(),lr=.002,weight_decay=1e-4,fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00006)
    history=[]
    start=time.time()
    for t in range(steps):
        idx=torch.randint(n,(bsize,),device="cuda")
        batch=mini(data,idx,True,noise)
        optimizer.zero_grad(set_to_none=True)
        loss,parts=objective(policy,batch,one)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
        if t==0 or (t+1)%250==0 or t+1==steps:
            rec=dict(step=t+1,time=time.time()-start,parts=parts.tolist(),train=metrics(policy,data))
            print(name,SKILLS[skill],rec,flush=True)
            history.append(rec)
    stream=io.BytesIO()
    torch.save(policy.state_dict(),stream)
    publish(run/(SKILLS[skill]+".pt"),stream.getvalue())
    publish(run/(SKILLS[skill]+".json"),history)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--draws",type=int,default=20)
    ap.add_argument("--steps",type=int,default=3000)
    ap.add_argument("--batch",type=int,default=12)
    ap.add_argument("--seed",type=int,default=9288)
    ap.add_argument("--one",action="store_true")
    ap.add_argument("--noise",type=float,default=0.)
    args=ap.parse_args()
    plan=load(PLAN)
    check(0<args.steps<=plan["train"]["max_updates_per_run"] and args.draws<=plan["draws"]["demo_fit"],"Budget")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    rows=[r for r in scheduled() if r["role"]=="demo_fit" and r["draw"]<args.draws]
    check(all((CACHE/(r["slot"]+".json")).exists() for r in rows),"Wait for complete fit group")
    run=OUT/"actors"/args.name
    run.mkdir(parents=True,exist_ok=False)
    files=["actors.py","features.py","precompute.py","control_data.py","sensors.py","imitate.py","actuator.py"]
    hashes={k:digest(HERE/k) for k in files}
    for k in files:
        publish(run/"code"/k,(HERE/k).read_bytes())
    publish(run/"fit.json",dict(params=vars(args),sources=hashes,registry=digest(MANIFEST),
            inputs={r["slot"]:digest(CACHE/(r["slot"]+".json")) for r in rows}))
    for stage in range(3):
        train(args.name,stage,rows,args.steps,args.batch,args.seed,args.one,args.noise)
    publish(run/"bundle.json",{p.name:digest(p) for p in run.iterdir() if p.is_file()})


if __name__=="__main__":
    main()
