"""Retrospective grip learning on Pool A. The reader is the only learned B dependency."""
from dataclasses import dataclass
import copy
import torch
import numpy as np
from training.world_model.models_v2 import ForecastBank
from .contracts import check,OUT,load
from .targets import relabel,weights_digest
from .fit import freeze,optimize
from .dynamics import mean_if_valid
from .memory import Support,EpisodicMemoryBank


@dataclass(frozen=True)
class Session:
    token: str
    group: str
    role: str
    draw: int
    start: int
    end: int


def sessions(rows):
    result=[]
    for r in rows:
        check(r["role"] in ("A_fit","A_valid","practice"),"Only legal pickup sessions")
        f=OUT/"slots"/r["slot"]
        result.append(Session(r["slot"],r["group"],r["role"],r["draw"],
                    load(f/"started.json")["started"],load(f/"outcome.json")["finished"]))
    return result


def empty(x,width=4):
    return [(x.new_zeros(len(x),7),x.new_zeros(len(x),7)) for _ in range(width//4)]


@torch.no_grad()
def inputs(model,d):
    check(not model.training and not any(p.requires_grad for p in model.parameters()),"Mutable Base")
    p=model(d["x0"],d["a"],d["g"])
    return p["z0"],p["zL"],p["zA"],d["view"],d["a"][:,-2:],d["g"]


def evaluate(bank,x,ctx,idx=None):
    if idx is not None:
        x=tuple(t[idx] for t in x)
        ctx=[(a[idx],b[idx]) for a,b in ctx]
    return bank(*x,ctx)


def select_sessions(items,device):
    check(all(s.role=="A_fit" for s in items),"Fit input leakage")
    def select(low,high):
        return torch.tensor([i for i,r in enumerate(items) if low<=r.draw<high],device=device,dtype=torch.long)
    ids=[select(a,b) for a,b in [(0,8),(8,10),(10,12)]]
    check(sum(map(len,ids))==len(items) and all(len(z)>0 for z in ids),"Bad support allocation")
    sets=[{items[i].group for i in ix.tolist()} for ix in ids]
    check(not any(sets[i]&sets[j] for i in range(3) for j in range(i)),"Overlapping sessions")
    return ids


@torch.no_grad()
def check_lift(targets,sessions,ref):
    # Compare lift to independently collected A arrivals, without a B reference bank.
    # Radius is taken from the fit-only upper tail of leave-group-out nearest distances.
    # Keep the same eligibility mask when an independent second block is appended.
    t=targets["arrival"][:,:4]
    valid=ref[targets["okA"][ref]]
    check(len(valid)>1,"No reference arrivals")
    scale=t[valid].std(0,unbiased=False).clamp_min(.001)
    ref_groups=[sessions[i].group for i in valid.tolist()]
    other=torch.tensor([[r.group!=s for s in ref_groups] for r in sessions],device=t.device)
    def nearest(data):
        return torch.cdist(torch.nan_to_num(data)/scale,t[valid]/scale).masked_fill(~other,torch.inf).amin(1)
    a=nearest(t)[valid]
    check(torch.isfinite(a).all(),"Need multiple independent arrival groups")
    bound=torch.quantile(a,.95).clamp_min(.001)
    dist=nearest(targets["lift"][:,:4])
    return (dist<=bound)&targets["okL"],dict(radius=float(bound),compared=int(targets["okL"].sum()),
            compatible=int(((dist<=bound)&targets["okL"]).sum()))


def error(pred,targets,idx,scale,subset=slice(None)):
    validL=targets["okL"][idx]
    validA=targets["okA"][idx]
    l=targets["lift"][idx,subset]
    a=targets["arrival"][idx,subset]
    return {k:mean_if_valid(pred[k][:,subset]/scale,y/scale,mask) for k,y,mask in (
            ("lift",l,validL),("arrival",a,validA),("delta",a-l,validA&validL))}


def residuals(pred,t):
    return torch.stack((t["lift"]-pred["prior_lift"],
           t["arrival"]-t["lift"]-pred["prior_delta"]),1)


def build_memory(s,x,key,pred,t,prior_ids,support_ids,prior_hash,config,*,branch=0):
    allowed={s[i].token for i in support_ids.tolist()}
    prior_groups=frozenset(s[i].group for i in prior_ids.tolist())
    entries=[]
    res=residuals(pred,t).detach()
    for i in support_ids.tolist():
        valid=torch.stack((t["okL"][i],t["okA"][i]&t["okL"][i]))
        entries.append(Support(s[i].role,s[i].group,s[i].group,s[i].end,key[i],x[-1][i],
            x[-2][i],res[i,:,4*branch:4*(branch+1)],valid,t["reader"],prior_hash,s[i].token,prior_groups))
    return EpisodicMemoryBank(entries,reader_sha=t["reader"],prior_sha=prior_hash,
        permitted=allowed,visual_scale=config["kernel_key"],action_scale=config["kernel_action"])


def contexts(memories,items,x,up,idx):
    ctx=empty(x[0],len(memories)*4)
    donors={}
    for i in idx.tolist():
        s=items[i]
        for j,memory in enumerate(memories):
            values,used=memory.read(up["key"][i],x[-2][i:i+1],x[-1][i],
                         group=s.group,session=s.group,cutoff=s.start)
            for stage,v in enumerate(values):
                ctx[j][stage][i]=v[0]
            donors.setdefault(s.token,[]).append(used)
    return ctx,donors


def prior_digest(branch):
    return weights_digest(torch.nn.ModuleList([branch.f,branch.lift,branch.carry,
                                               branch.codes,branch.visual_units]))


@torch.no_grad()
def evaluate_accuracy(pred,t,scale):
    check(t["okA"].any(),"No arrival evidence")
    idx=torch.arange(len(t["okA"]),device=scale.device)
    return dict(nL=int(t["okL"].sum()),nA=int(t["okA"].sum()),
        standardized_mse={k:float(v) for k,v in error(pred,t,idx,scale).items()},
        rmse=float(((pred["arrival"][t["okA"]]-t["arrival"][t["okA"]])**2).mean().sqrt()))


def train_forecast(model,reader,up,s,valid,vs,cfg,seed,*,parent=None):
    check(all(r.role=="A_valid" for r in vs) and not {r.group for r in s}&{r.group for r in vs},
          "Invalid validation lineage")
    dev=up["x0"].device
    ids,practice,query=select_sessions(s,dev)
    torch.manual_seed(227+seed)
    t=relabel(reader,up)
    vt=relabel(reader,valid)
    x=inputs(model,up)
    vx=inputs(model,valid)
    if parent is None:
        pred=ForecastBank().to(dev)
    else:
        pred=copy.deepcopy(parent)
        pred.widen()
    width=t["arrival"].shape[1]
    check(len(pred.branches)*4==width,"Reader agreement")
    j=len(pred.branches)-1
    branch=pred.branches[j]
    segment=slice(4*j,4*j+4)
    base_codes=t["arrival"][ids,segment][t["okA"][ids]]
    branch.codes.fit(base_codes,.001)
    branch.visual_units.fit(x[3][ids],.03)
    compatible,diagnostic=check_lift(t,s,ids)
    # Compatibility masks lift and difference targets only. All measured arrivals remain.
    t["okL"]=compatible
    null=empty(x[0],width)
    config=cfg["train"]
    def objective(indices,ctx):
        y=evaluate(pred,x,ctx,indices)
        return error(y,t,indices,branch.codes.scale,segment)
    training=optimize([branch],config["forecast_updates"],config,dev,ids,
                     lambda indices:objective(indices,null))
    branch.freeze_prior()
    hashes=[prior_digest(b) for b in pred.branches]
    with torch.no_grad():
        prior=evaluate(pred,x,null)
    memories=[build_memory(s,x,up["key"],prior,t,ids,practice,h,cfg["A"],branch=i)
              for i,h in enumerate(hashes)]
    eta,donors=contexts(memories,s,x,up,query)
    supported=any(bool(z[query,-1].any()) for z in eta[-1])
    if supported:
        context_fit=optimize([branch],config["context_updates"],config,dev,query,
                             lambda indices:objective(indices,eta))
    else:
        context_fit={"status":"unsupported"}
    freeze(pred)
    check(hashes==[prior_digest(b) for b in pred.branches],"Prior changed during correction")
    vcontext,visible=contexts(memories,vs,vx,valid,torch.arange(len(vs),device=dev))
    scale=torch.cat([b.codes.scale for b in pred.branches])
    with torch.no_grad():
        no_help=evaluate(pred,vx,empty(vx[0],width))
        with_help=evaluate(pred,vx,vcontext)
    receipt=dict(seed=seed,reader=t["reader"],priors=hashes,prior_fit=training,context_fit=context_fit,
            lift_domain=diagnostic,prior=[s[i].token for i in ids.tolist()],
            practice=[s[i].token for i in practice.tolist()],donors=donors,validation_donors=visible,
            baseline=evaluate_accuracy(no_help,vt,scale),forecast=evaluate_accuracy(with_help,vt,scale))
    return pred,memories,receipt
