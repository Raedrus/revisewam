"""Learn short-horizon command effects on the transitions that actually occurred."""
from dataclasses import dataclass
import copy
import time
import numpy as np
import torch
from torch.nn import functional as F
from training.world_model.models_v2 import PandaFK,ActionDynamics,B,H,STATE
from .contracts import check
from .actuator import imagine


@dataclass
class Steps:
    x: torch.Tensor
    u: torch.Tensor
    g: torch.Tensor
    q: torch.Tensor
    tip: torch.Tensor
    gap: torch.Tensor
    b: torch.Tensor
    event: torch.Tensor
    remaining: torch.Tensor
    starts: torch.Tensor

    def __len__(self):
        return len(self.x)


def transitions(episodes,j,device="cuda"):
    stem=f"step{j}_"
    xs=[d for d in episodes if stem+"x" in d]
    check(xs,"Missing skill")
    size=np.array([len(d[stem+"x"]) for d in xs])
    check((size>0).all(),"Empty segment")
    defcat=lambda k:torch.from_numpy(np.concatenate([d[stem+k] for d in xs])).to(device)
    x,u,g,q,e=map(defcat,("x","u","goal","q1","e"))
    check(x.shape==(size.sum(),STATE) and u.shape==q.shape and len(e)==len(x),"Sampling")
    remaining=torch.tensor(np.concatenate([np.arange(n,0,-1) for n in size]),device=device)
    starts=torch.tensor(np.cumsum(size)-size,device=device)
    b=torch.zeros_like(x[:,:B])
    b[:-1]=x[1:,:B]
    b[remaining==1]=0
    with torch.no_grad():
        fk=PandaFK().to(device)
        tip=torch.cat([fk(batch)[0] for batch in q.split(4096)])
    return Steps(x,u,g,q,tip,q[:,-2:].sum(-1),b,e,remaining,starts)


def measured_match(imagined,observed,tolerance):
    diff=(imagined-observed).abs()
    return (diff[:,:7].amax(-1)<=tolerance[0])&(diff[:,7:].amax(-1)<=tolerance[1])


def masked(loss,eligible):
    # All tensors are finite. Missing final embeddings are explicitly zero placeholders.
    return (loss*eligible.float()).sum()/eligible.sum().clamp_min(1.)


def losses(out,data,i,scale,eligible):
    pred=out["state"]
    def mse(z):
        return z.square().mean(-1)
    latent=masked(mse((pred[:,:B]-data.b[i])/scale[:B]),eligible & (data.remaining[i]>1))
    joints=masked(mse((pred[:,B:B+9]-data.q[i])/scale[B:B+9]),eligible)
    tip=masked(mse((out["tip"]-data.tip[i])/scale[-4:-1]),eligible)
    gap=masked(((out["gap"]-data.gap[i])/scale[-1]).square(),eligible)
    evt=masked(F.cross_entropy(out["event"],data.event[i],reduction="none"),eligible)
    return torch.stack((latent,joints,tip,gap,evt))


def unroll(model,actor,fk,data,idx,weights,tol,*,closed_loop):
    x=data.x[idx]
    alive=torch.ones_like(idx,dtype=torch.bool)
    costs=x.new_zeros(5)
    matches=[]
    for h,w in enumerate(weights):
        # Out-of-range positions never refer to an adjacent trajectory.
        alive=alive & (data.remaining[idx]>h)
        i=idx+torch.minimum(torch.full_like(idx,h),data.remaining[idx]-1)
        q=x[:,B:B+9]
        if closed_loop:
            _,pinv=fk(q)
            act,e=actor.decode(x[:,:B],data.g[i],pinv)
            u=imagine(q,act[:,0])
            decision=2-e[:,0].flip(-1).argmax(-1)
            alive=alive & (decision!=2) & measured_match(u,data.u[i],tol)
        else:
            u=data.u[i]
        matches.append(alive.sum())
        out=model(x,u,data.g[i])
        costs=costs+w*losses(out,data,i,model.target_scale,alive)
        x=out["state"]
        if closed_loop:
            alive=alive & (decision==0)
        else:
            # The training-time replay knows the camera cadence of the recorded command.
            # This corrects only the exposure clock at a partial boundary interval.
            x=torch.cat((x[:,:-1],((data.x[i,-1:]+1)%3)),1)
    return costs,torch.stack(matches)


@torch.no_grad()
def predict(model,d):
    keys=["q","tip","gap","b","event"]
    y={k:[] for k in keys}
    for i in torch.arange(len(d),device=d.x.device).split(4096):
        out=model(d.x[i],d.u[i],d.g[i])
        vals=(out["state"][:,B:B+9],out["tip"],out["gap"],out["state"][:,:B],out["event"].argmax(-1))
        for k,v in zip(keys,vals):
            y[k].append(v)
    return {k:torch.cat(v) for k,v in y.items()}


@torch.no_grad()
def metrics(model,d):
    y=predict(model,d)
    q0=d.x[:,B:B+9]
    fk=PandaFK().to(q0.device)
    p0=torch.cat([fk(batch)[0] for batch in q0.split(4096)])
    valid=d.remaining>1
    def error(q,tip,gap,b):
        return dict(arm_mae_mrad=float(1000*(q[:,:7]-d.q[:,:7]).abs().mean()),
             gap_mae_mm=float(1000*(gap-d.gap).abs().mean()),
             tip_mm=float(1000*torch.linalg.vector_norm(tip-d.tip,dim=-1).mean()),
             embedding_mse=float((b[valid]-d.b[valid]).square().mean()))
    return dict(n=len(d),prediction=error(y["q"],y["tip"],y["gap"],y["b"]),
          persistence=error(q0,p0,q0[:,-2:].sum(-1),d.x[:,:B]),
          event_accuracy=float((y["event"]==d.event).float().mean()))


def train_step(j,actor,train,valid,config,seed,*,blind=False):
    torch.manual_seed(seed+61*j)
    actor.eval().requires_grad_(False)
    model=ActionDynamics(j).to(train.x.device)
    model.calibrate(train.x,train.u,train.g,train.b,train.remaining>1,train.q,train.tip,train.gap,blind=blind)
    fk=PandaFK().to(train.x.device)
    opt=torch.optim.AdamW(model.parameters(),lr=config["lr"],weight_decay=config["weight_decay"])
    steps=config["step_updates"]
    closed=config["rollout_updates"]
    total=steps+closed
    cos=torch.optim.lr_scheduler.CosineAnnealingLR(opt,total,eta_min=config["lr"]*.08)
    counts=torch.zeros(H,device=train.x.device,dtype=torch.long)
    start=time.monotonic()
    progress=[]
    for t in range(total):
        idx=torch.randint(len(train.x),(config["batch_windows"],),device=train.x.device)
        autoreg=t>=steps
        weights=config["step_weights"][:1] if t<steps//2 else config["step_weights"]
        scores,matches=unroll(model,actor,fk,train,idx,weights,config["match_tolerance"],closed_loop=autoreg)
        if autoreg:
            counts+=matches
        opt.zero_grad(set_to_none=True)
        scores.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        cos.step()
        if t+1 in (1,steps//2,steps,total):
            progress.append(dict(step=t+1,terms=scores.detach().tolist()))
    val=metrics(model,valid)
    receipt=dict(skill=j,blind=blind,seed=seed,n=len(train.x),seconds=time.monotonic()-start,
            history=progress,eligible=counts.tolist(),validation=val)
    return model.eval().requires_grad_(False),receipt
