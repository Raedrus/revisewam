"""Parameter-isolated repair recipes. No execution on qualification or confirmation records."""
from dataclasses import dataclass
import copy
import torch
from torch.nn import functional as F
from .contracts import check
from .fit import freeze,optimize
from .targets import weights_digest
from .dynamics import mean_if_valid


@dataclass(frozen=True,slots=True)
class Allocation:
    parent: str
    stream: str
    round: int
    correction: frozenset
    refresh: frozenset
    prohibited: frozenset
    steps: int
    examples: int

    def __post_init__(self):
        check(self.stream in ("C1","C2") and self.parent and self.round>=0,"Unallocated stream")
        check(not self.correction&self.refresh and not (self.correction|self.refresh)&self.prohibited,
              "Validation evidence in repair")
        check(self.steps>0 and self.examples>0,"Missing budget")


@dataclass(frozen=True,slots=True)
class Correction:
    group: str
    version: str
    skill: int
    tick: int
    observed: int
    b: torch.Tensor
    goal: torch.Tensor
    inverse: torch.Tensor
    target: torch.Tensor
    eligible: torch.Tensor
    source: str
    issued_digest: str


def corrected_actor(actor,samples,retained,permit,config,*,seed):
    """A one-row correction can update only the motor head of the indicated actor.

    Inputs contain the actor state at the true pre-command exposure. Retained
    examples come from the immutable parent demonstration partition. No event
    target or future action is fabricated from a one-step request.
    """
    check(type(permit) is Allocation and permit.stream=="C2","Cannot update actors in C1")
    check(samples and retained and permit.refresh,"No correction, retention or refresh evidence")
    check(len({s.group for s in samples})<=permit.examples,"Interaction cap exceeded")
    seen=set()
    for i,r in enumerate([*samples,*retained]):
        check(type(r) is Correction and r.version==permit.parent and r.skill==actor.skill,"Stale encoder")
        check(r.observed<=r.tick<r.observed+3 and r.issued_digest,"Invalid timing or provenance")
        key=r.issued_digest,r.tick
        check(key not in seen,"Duplicate action supervision")
        seen.add(key)
        if i<len(samples):
            check(r.group in permit.correction and r.source in ("teacher_query","verified_recovery"),
                  "Ineligible expert action")
        else:
            check(r.group not in (permit.correction|permit.refresh|permit.prohibited)
                  and r.source=="demo_fit","Invalid retention source")
        check(r.b.shape==(64,) and r.goal.shape==((6,) if r.skill==0 else (3,))
              and r.inverse.shape==(7,6) and r.target.shape==r.eligible.shape==(8,)
              and r.eligible.dtype==torch.bool and r.eligible.any(),"Bad supervised action")
        check(torch.isfinite(r.target[r.eligible]).all(),"Invalid label")
    current=weights_digest(actor)
    trial=freeze(copy.deepcopy(actor))
    trial.motor.requires_grad_(True)
    device=next(actor.parameters()).device
    torch.manual_seed(seed)
    def tensors(records):
        return {key:torch.stack([getattr(r,key).detach() for r in records]).to(device)
                for key in ("b","goal","inverse","target","eligible")}
    fresh,old=map(tensors,(samples,retained))
    weight=torch.tensor([.05]*7+[.02],device=device)

    def loss(x,idx):
        pred=trial.decode(x["b"][idx],x["goal"][idx],x["inverse"][idx])[0][:,0]
        valid=x["eligible"][idx]
        delta=(pred-x["target"][idx])/weight
        return F.smooth_l1_loss(delta[valid],torch.zeros_like(delta[valid]),beta=.1)

    def lossfn(idx):
        replay=torch.randint(len(retained),(len(idx),),device=device)
        return dict(correction=loss(fresh,idx),retention=loss(old,replay))

    stats=optimize([trial],permit.steps,config,device,torch.arange(len(samples),device=device),lossfn)
    # AdamW also decays zero-gradient rows. Preserve every output with no supervision.
    with torch.no_grad():
        taught=torch.zeros(64,device=device,dtype=torch.bool)
        taught[:8]=fresh["eligible"].any(0)|old["eligible"].any(0)
        for k in ("weight","bias"):
            getattr(trial.motor,k)[~taught]=getattr(actor.motor,k)[~taught]
    check(current==weights_digest(actor),"Parent policy mutated")
    for key,param in actor.state_dict().items():
        if not key.startswith("motor."):
            check(torch.equal(param,trial.state_dict()[key]),"Unexpected actor write")
    return freeze(trial),stats


def fit_forecast_only(parent,x,targets,contexts,groups,permit,config,seed):
    """Repair only G on eligible, previously frozen reader targets."""
    from .forecast import evaluate,error
    check(type(permit) is Allocation and groups and set(groups)<=permit.correction
          and len(set(groups))<=permit.examples,"Unauthorized data")
    check(all(len(t)==len(groups) for t in x) and len(targets["okA"])==len(groups),"Row mismatch")
    check(targets["okA"].any() and targets.get("reader"),"Unavailable reader targets")
    check(all(not t.requires_grad for t in x),"Repair would leak into upstream models")
    trial=copy.deepcopy(parent)
    check(len(trial.branches)==1,"K=0 forecast repair only")
    original=weights_digest(parent)
    torch.manual_seed(seed)
    branch=trial.branches[0]
    for m in (branch.f,branch.lift,branch.carry):
        m.requires_grad_(True)
    dev=x[0].device
    def loss(i):
        return error(evaluate(trial,x,contexts,i),targets,i,branch.codes.scale)
    check(all(not t[:,-1].any() for pair in contexts for t in pair),"Stale memory in prior update")
    stats=optimize([trial],permit.steps,config,dev,torch.arange(len(groups),device=dev),loss)
    check(original==weights_digest(parent),"Parent G mutated")
    stats["invalidated"]=["memory","calibration"]
    return freeze(trial),stats
