"""Aggregate supervised, one-row PLACE corrections. No teacher execution in a rollout."""
import argparse
import io
import time
import torch
from torch.nn import functional as F
from .imitate import assemble,mini,objective,metrics
from .contracts import HERE,OUT,load,publish,digest,verify,check
from .policy import models
from .precompute import cached
from .corrections import DIR,read
from .registry import MANIFEST,PLAN,scheduled


def transition_loss(pred,x):
    # Teach the rare change in jaw target despite long runs of identical actions.
    # Compare with the previous command, never with a hidden event or physical grade.
    target=x["chunk"][:,:,0,7]
    valid=x["mask"][:,:,0]
    change=(valid & (target>=.0225) & (x["prev"][:,:,7]<.0225))
    z=F.smooth_l1_loss(pred[:,:,0,7]/.04,target/.04,beta=.1,reduction="none")
    return (z*change).sum()/change.sum().clamp_min(1)


@torch.no_grad()
def first_open(model,data):
    x=mini(data,torch.arange(len(data["goal"]),device="cuda"),False)
    pred,_=model(x)
    a=(pred[:,:,0,7]>=.0225)&x["mask"][:,:,0]
    b=(x["chunk"][:,:,0,7]>=.0225)&x["mask"][:,:,0]
    same=a.any(1)&b.any(1)
    return dict(open=int(a.any(1).sum()), expert=int(b.any(1).sum()),both=int(same.sum()),
                excess=int((a.any(1)&~b.any(1)).sum()), n=len(a))


def fit(args):
    plan=load(PLAN)
    check(0<args.steps<=plan["train"]["max_updates_per_run"] and args.stop in (4,8,12),"Fit cap")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    base=OUT/"actors"/args.parent
    actor=models(base)[2].train().requires_grad_(True)
    run=OUT/"actors"/args.name
    run.mkdir(exist_ok=False)
    for name in ("grasp.pt","carry.pt"):
        publish(run/name,(base/name).read_bytes())
    rows=scheduled()
    demos=[r for r in rows if r["role"]=="demo_fit"]
    roll=[r for r in rows if r["role"]=="actor_rollin_fit" and r["draw"]<args.stop]
    src=load(base/"fit.json")["sources"]|{k:digest(HERE/k) for k in ("refit.py","corrections.py","imitate.py")}
    for k in src:
        check(digest(HERE/k)==src[k],"Code mismatch")
        publish(run/"code"/k,(HERE/k).read_bytes())
    inputs={r["slot"]:digest(OUT/"imitation"/(r["slot"]+".json")) for r in demos}
    queries={r["slot"]:digest(DIR/(r["slot"]+".json")) for r in roll}
    publish(run/"fit.json",dict(parent=digest(base/"bundle.json"),params=vars(args),sources=src,
          inputs=inputs,queries=queries,registry=digest(MANIFEST)))
    demos=[e for r in demos if (e:=cached(r,2))]
    data=assemble(demos,"cuda")
    corrections=[e for r in roll if (e:=read(r))]
    extra=assemble(corrections,"cuda")
    print("before",first_open(actor,data),first_open(actor,extra),flush=True)
    opt=torch.optim.AdamW(actor.parameters(),lr=args.lr,weight_decay=.0001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps,eta_min=.00002)
    def part(dataset,batch,scale):
        idx=torch.randint(len(dataset["goal"]),(batch,),device="cuda")
        x=mini(dataset,idx,True,scale)
        task,_=objective(actor,x)
        act,_=actor(x)
        return task,transition_loss(act,x)
    history=[]
    start=time.time()
    for t in range(args.steps):
        opt.zero_grad(set_to_none=True)
        main,jump=part(data,16,args.noise)
        extra_loss,onset=part(extra,8,.24)
        loss=main+args.focus*jump+.35*extra_loss+args.focus*onset
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(),.6,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if (t+1)%250==0 or (t+1)==args.steps:
            step=dict(step=t+1,time=time.time()-start,loss=float(loss),demo=first_open(actor,data),
                      query=first_open(actor,extra),train=metrics(actor,data))
            history.append(step)
            print(step,flush=True)
    buf=io.BytesIO()
    torch.save(actor.state_dict(),buf)
    publish(run/"place.pt",buf.getvalue())
    publish(run/"place.json",history)
    publish(run/"bundle.json",{p.name:digest(p) for p in run.iterdir() if p.is_file()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("parent")
    p.add_argument("stop",type=int)
    p.add_argument("--seed",type=int,default=13661)
    p.add_argument("--steps",type=int,default=2400)
    p.add_argument("--lr",type=float,default=.0004)
    p.add_argument("--noise",type=float,default=.55)
    p.add_argument("--focus",type=float,default=.06)
    fit(p.parse_args())
