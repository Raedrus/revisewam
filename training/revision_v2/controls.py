"""Fixed-authority comparisons for retrospective and endpoint experiments."""
import copy
import torch
from torch import nn
from training.world_model.models_v2 import mlp,Moments,GripForecasterV2,EventSupport
from .contracts import check
from .targets import outcome_losses
from .targets import relabel,conditional_metrics,batch
from .fit import freeze,optimize,observed_code
from .forecast import evaluate,error,select_sessions,empty,check_lift
from .planner import joint


class WidthControl(nn.Module):
    """Eight coordinates with no new wrist evidence."""
    def __init__(self,reader):
        super().__init__()
        self.core=freeze(copy.deepcopy(reader.core))
        self.extra=mlp(4,4)

    def train(self,mode=True):
        super().train(mode)
        self.core.eval()
        return self

    def expand(self,c):
        return torch.cat([c,self.extra(c)],-1)

    def forward(self,*wrist):
        return self.expand(self.core(*wrist))


class DirectQ(nn.Module):
    """Trained directly on the same measured B codes. No PLACE prefix or initializer."""
    def __init__(self):
        super().__init__()
        self.net=mlp(4+32,2)
        self.outcomes=EventSupport(2)

    def forward(self,c,v):
        return self.outcomes(self.net(torch.cat((c,v),-1)))


def train_direct_q(reader,fixture,fit,valid,cfg,seed):
    torch.manual_seed(seed+313)
    dev=fit["y"].device
    q=DirectQ().to(dev)
    q.outcomes.fit(fit["y"])
    with torch.no_grad():
        c=observed_code(reader,fit)
        v=fixture(fit["nest"])
    allowed=fit["entered"].nonzero().flatten()
    stats=optimize([q],cfg["outcome_updates"],cfg,dev,allowed,
        lambda i:outcome_losses(q(c[i],v[i]),fit["y"][i]))
    with torch.no_grad():
        logits=q(observed_code(reader,valid),fixture(valid["nest"]))
        stats["validation"]=conditional_metrics(logits,valid["y"])
    return freeze(q),stats


class DirectGrip(nn.Module):
    """Predict legal grip targets without simulated commands, with optional residual context."""
    def __init__(self):
        super().__init__()
        self.block=GripForecasterV2()
        self.embedding=nn.Sequential(nn.Linear(768,64),nn.SiLU())

    def forward(self,view,a,g,ctx):
        h=self.embedding(self.block.visual_units.normalize(view))
        return self.block(h,h,h,view,a,g,*ctx)


def train_direct(reader,fit,s,cfg,seed):
    torch.manual_seed(733+seed)
    dev=fit["x0"].device
    q=DirectGrip().to(dev)
    ids,practice,query=select_sessions(s,dev)
    t=relabel(reader,fit)
    t["okL"],domain=check_lift(t,s,ids)
    view,a,g=fit["view"],fit["a"][:,4:],fit["g"]
    q.block.visual_units.fit(view[ids],.03)
    q.block.codes.fit(t["arrival"][ids][t["okA"][ids]],.001)
    ctx=empty(view)[0]
    def terms(i,eta):
        p=q(view[i],a[i],g[i],tuple(x[i] for x in eta))
        return error(p,t,i,q.block.codes.scale)
    stat=optimize([q],cfg["train"]["forecast_updates"],cfg["train"],dev,ids,lambda i:terms(i,ctx))
    q.block.freeze_prior()
    freeze(q.embedding)
    with torch.no_grad():
        p=q(view,a,g,ctx)
    from .forecast import contexts,build_memory
    from .targets import weights_digest
    x=(view,a,g)
    hash_prior=weights_digest(nn.ModuleList([q.embedding,q.block.f,q.block.lift,q.block.carry,
                                             q.block.codes,q.block.visual_units]))
    mem=build_memory(s,x,fit["key"],p,t,ids,practice,hash_prior,cfg["A"])
    eta,donors=contexts([mem],s,x,fit,query)
    if any(bool(z[query,-1].any()) for z in eta[0]):
        stat["context"]=optimize([q],cfg["train"]["context_updates"],cfg["train"],
                                 dev,query,lambda i:terms(i,eta[0]))
    stat.update(donors=donors,lift_domain=domain)
    return freeze(q),mem,stat


class SimpleBank(nn.Module):
    """No learned projection of DINO keys. Receives successful A endpoints from fit only."""
    def __init__(self,n):
        super().__init__()
        self.register_buffer("keys",torch.empty(n,12288,dtype=torch.float64))
        self.register_buffer("commands",torch.empty(n,2))
        self.register_buffer("values",torch.empty(n,4))

    @classmethod
    def make(cls,reader,fit,s):
        check(all(row.role=="A_fit" for row in s),"Unpermitted donors")
        labels=relabel(reader,fit)
        keep=labels["okA"]
        check(keep.any(),"No arrival donors")
        m=cls(int(keep.sum())).to(fit["x0"].device)
        m.keys.copy_(fit["key"][keep])
        m.commands.copy_(fit["a"][keep,4:])
        m.values.copy_(labels["arrival"][keep])
        return freeze(m),[r.token for r,k in zip(s,keep.tolist()) if k]

    def forward(self,key,a,bk,ba):
        check(key.shape==(12288,) and key.dtype==torch.float64 and bk>0 and ba>0,"Bank lookup")
        d=((self.commands[None]-a[:,None])/ba).square().sum(-1)
        dist=((self.keys-key)/bk).square().sum(-1).to(a)
        matching=(d==d.amin(-1,keepdim=True)).to(a)
        mean=matching@self.values/matching.sum(-1,keepdim=True)
        kernel=(-(d+dist[None])*.5).softmax(-1)
        return mean,kernel@self.values


def shuffle_target(labels,group,goal,seed):
    """Move the pair of extension targets together, never the first four coordinates."""
    result={k:v.clone() if isinstance(v,torch.Tensor) else v for k,v in labels.items()}
    check(labels["arrival"].shape[-1]==8,"Extension required")
    buckets={}
    for i,(k,a) in enumerate(zip(group,goal)):
        sig=(tuple(a),bool(labels["okA"][i]),bool(labels["okL"][i]))
        buckets.setdefault(sig,{}).setdefault(k,[]).append(i)
    gen=torch.Generator().manual_seed(seed)
    for bucket in buckets.values():
        ordered=[list(bucket.values())[i] for i in torch.randperm(len(bucket),generator=gen).tolist()]
        if len(ordered)==1:
            raise ValueError("Insufficient grouped support for matched shuffle")
        check(len({len(v) for v in ordered})==1,"Cannot split sibling trials")
        for a,b in zip(ordered,ordered[1:]+ordered[:1]):
            for name in ("lift","arrival"):
                result[name][a,4:]=labels[name][b,4:]
    return result
