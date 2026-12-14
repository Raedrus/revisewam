"""Read only frozen step weights. Each query produces three predictions before dispatch."""
import numpy as np
import torch
from training.revision_v2.contracts import ROOT,check,digest,load
from training.revision_v2.actuator import dispatch
from training.world_model.models_v2 import ActionDynamics
from .contracts import OLD,PARENT

SEEDS=(17,29,53)
PREFIX=("base.grasp.step.","base.carry.step.","score.place.step.")
PRIOR=ROOT/"reports/revision-v2-20261214/action-effects.json"
LEGACY=ROOT/"plans/revision-v2-archive.json"


def files():
    result=[PRIOR,LEGACY,ROOT/"training/world_model/models_v2.py"]
    for s in SEEDS:
        result.extend(OLD/"k0-compact"/str(s)/("core."+ext) for ext in ("json","pt"))
        result.extend(OLD/"k0"/str(s)/f"blind{j}.{ext}" for j in range(3) for ext in ("json","pt"))
    return result


def load_laws():
    result=[]
    identity=digest(PARENT/"bundle.json")
    for seed in SEEDS:
        path=OLD/"k0-compact"/str(seed)
        receipt=load(path/"core.json")
        check(receipt["actor"]==identity and receipt["payload"]==digest(path/"core.pt") and
              receipt["signature"]==load(PRIOR)["seeds"][str(seed)]["model"],"Unverified parent dynamics")
        payload=torch.load(path/"core.pt",map_location="cpu",weights_only=True)["weights"]
        bank=[]
        for j,prefix in enumerate(PREFIX):
            a=ActionDynamics(j)
            a.load_state_dict({k[len(prefix):]:v for k,v in payload.items() if k.startswith(prefix)},strict=True)
            f=OLD/"k0"/str(seed)/f"blind{j}.pt"
            check(digest(f)==load(f.with_suffix(".json"))["file"],"Unverified command-blind control")
            b=ActionDynamics(j)
            b.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
            check(a.command_use.item()==1 and b.command_use.item()==0,"Missing matched control")
            bank.append((a.requires_grad_(False).eval(),b.requires_grad_(False).eval()))
        result.append(bank)
    return result


@torch.no_grad()
def forecast(bank,p,latent,actor_first,joint,deltas):
    check(joint==1 and tuple(deltas)==(-.0075,0.,.0075) and actor_first.shape==(8,) and
          latent.shape==(64,) and np.isfinite(latent).all(),"Invalid motion probe")
    q=p.q[-1]
    targets=[]
    for delta in deltas:
        row=actor_first.copy()
        row[joint]+=delta
        targets.append(dispatch(q,row))
    state=np.r_[latent,q,p.previous,float(p.tick-p.observed)].astype(np.float32)
    x=torch.from_numpy(state)[None].expand(3,-1)
    u=torch.tensor(np.stack(targets))
    g=torch.tensor(p.goal)[None].expand(3,-1)
    results={}
    for seed,fns in zip(SEEDS,bank,strict=True):
        active,blind=fns[p.stage]
        for name,model in (("action",active),("blind",blind)):
            post=model(x,u,g)["state"][:,64:73]
            check(torch.isfinite(post).all(),"Invalid frozen forecast")
            if name=="blind":
                check(torch.equal(post[0],post[1]) and torch.equal(post[0],post[2]),"Blind control saw action")
            results[name+str(seed)]=post.numpy()
    for kind in ("action","blind"):
        results[kind]=np.mean([results[kind+str(s)] for s in SEEDS],0,dtype=float)
    results.update(hold=np.tile(q,(3,1)),velocity=np.tile(2*q-p.q[-2],(3,1)),target=np.stack(targets))
    return dict(state=state.tolist(),goal=p.goal.tolist(),raw=actor_first.tolist(),
        targets=np.stack(targets).tolist(),predicted={k:v.tolist() for k,v in results.items()})
