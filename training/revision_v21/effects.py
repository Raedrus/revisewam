"""Sensor-only transition loss and matched action contrasts for ReviseWAM 2.1.

A probe, calibration, failed fork or confirmation trial cannot be fitted here.
Training prefixes stay within one skill invocation. Every actor member maintains
its own memory. The measured dispatch is a training target, never a suggested
command in a re-decoded rollout.
"""
from dataclasses import dataclass,fields
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_v2.contracts import check
from .math_mode import full_precision
from .pools import allow_fit,detached
from .rollout import State21,step,factual_prefix
from .events import GAP

HORIZONS=(1,2,3,6,9)


@dataclass(frozen=True,slots=True)
class ResponseWindow:
    initial: State21
    issued: torch.Tensor   # B,T,9 accepted target, no vetoed rows
    q: torch.Tensor        # B,T,9 measured after each accepted action
    view: torch.Tensor     # B,T,24 encoded using the current skill
    refresh: torch.Tensor  # B,T actual camera refresh including forced boundary
    outcome: torch.Tensor  # B,T continue, valid exit, failed exit, or -1 unknown
    event: torch.Tensor    # B,T actor's decision before dispatch, 0 or 1
    hidden: torch.Tensor   # B,T,members,40 memory after successor observation
    observed: torch.Tensor # B,T in-skill successor exists
    mode: torch.Tensor     # B,T gripper mode class or -1

    def __post_init__(self):
        s=self.initial
        check(type(s) is State21 and self.issued.ndim==3,"Missing invocation")
        n,h,_=self.issued.shape
        check(h in HORIZONS and n>0 and n==len(s.q) and s.valid.all() and not s.done.any(),
              "Invalid rollout window")
        for x,size in ((self.issued,(9,)),(self.q,(9,)),(self.view,(24,)),
                       (self.hidden,(s.actor.shape[1],40))):
            detached(x,(n,h,*size))
            check(x.device==s.q.device and x.dtype==s.q.dtype,"Device or dtype mismatch")
        for x in (self.observed,self.refresh,self.event,self.mode,self.outcome):
            check(x.shape==(n,h) and x.device==s.q.device,"Window labels")
        check(self.observed.dtype==self.refresh.dtype==torch.bool and
              self.outcome.dtype==self.event.dtype==self.mode.dtype==torch.long and
              ((self.outcome>=-1)&(self.outcome<3)).all() and
              ((self.mode>=-1)&(self.mode<3)).all() and
              ((self.event>=0)&(self.event<2)).all(),"Unsupported action or outcome")
        check(self.observed[:,:-1].all() and not self.event[:,:-1].any() and
              (self.outcome[:,:-1]<=0).all() and not (self.observed&(self.event==1)).any(),
              "A window cannot cross a skill switch")
        check(not (self.observed&(self.outcome>0)).any(),"Exit cannot supply recurrent supervision")
        check(not any(t.requires_grad for t in (getattr(s,f.name) for f in fields(s)) if isinstance(t,torch.Tensor)),
              "Past state must be a detached sensor input")


def scaled_huber(pred,target,mask,scale):
    if not mask.any():
        return pred[mask].sum()
    return F.smooth_l1_loss(pred[mask]/scale,target[mask]/scale)


def categorical(pred,target,mask):
    return F.cross_entropy(pred[mask],target[mask]) if mask.any() else pred[mask].sum()


def unroll(actors,fk,dynamics,w,recorded):
    check(type(w) is ResponseWindow and type(recorded) is bool,"Invalid supervision")
    s=w.initial
    history=[]
    with full_precision():
        for i in range(w.issued.shape[1]):
            s,item=step(actors,fk,dynamics,s,force_refresh=w.refresh[:,i] if recorded else None,
                        recorded=w.issued[:,i] if recorded else None)
            history.append((s,item))
    return history


def objective(actors,fk,dynamics,w,recorded):
    """Predict an observed response only while the factual branch survives.

    Before the first disagreement, and at that disagreement, supervise the
    proposed command and event. Never use the post-disagreement measurement
    as a world-model target. Exposure and switch mismatches censor recurrence.
    """
    trace=unroll(actors,fk,dynamics,w,recorded)
    def logs(key):
        return torch.stack([z[key] for _,z in trace],1)
    emitted=logs("issued")
    legal=~logs("excursion")
    match=factual_prefix(logs("applied"),w.issued,emitted)
    codes=2-logs("events").flip(-1).argmax(-1)
    observed=(logs("refresh")==w.refresh)&legal
    if not recorded:
        observed=observed&(codes==w.event)
    aligned=(observed&match).long().cumprod(1).bool()
    # The first disagreement still has a factual pre-action context.
    before=torch.cat((torch.ones_like(aligned[:,:1]),aligned[:,:-1]),1)
    after=before&match
    seen=after&observed&w.observed
    v=torch.stack([s.visual for s,_ in trace],1)
    h=torch.stack([s.actor[:,:,:40] for s,_ in trace],1)
    scale=w.q.new_tensor([.025]*7+[.003]*2)
    losses=dict(joint=scaled_huber(logs("raw_q"),w.q,after,scale),
            visual=scaled_huber(v,w.view,seen&w.refresh,1.),
            exit=categorical(logs("exit_logits"),w.outcome,after&(w.outcome>=0)),
            recurrent=scaled_huber(h,w.hidden,seen,1.),
            event=categorical(logs("events"),w.event,before))
    # In factual replay the applied row was supplied. Compute a fresh
    # bounded prediction for the imitation agreement term in both modes.
    from training.revision_v2.actuator import imagine
    q_before=torch.stack([w.initial.q]+[s.q for s,_ in trace[:-1]],1)
    proposed=imagine(q_before,logs("proposal"))
    losses["command"]=scaled_huber(proposed,w.issued,before,scale)
    modes=trace[0][1]["modes"]
    if modes is not None:
        losses["mode"]=categorical(logs("modes"),w.mode,before&(w.mode>=0))
    stats=dict(n=w.issued.shape[0],horizon=w.issued.shape[1],teacher_forced=recorded,
         prefix=aligned.sum(0).detach().cpu().tolist(),responses=after.sum(0).detach().cpu().tolist(),
         memory=seen.sum(0).detach().cpu().tolist(),events=((codes==w.event)&before).sum(0).detach().cpu().tolist(),
         event_n=before.sum(0).detach().cpu().tolist(),veto=int((logs("veto")&before).sum()),
         excursion=int((~legal&after).sum()))
    return losses,stats


def update(actors,fk,dynamics,optimizer,w,lineage,recorded):
    check(type(w) is ResponseWindow and len(lineage)==len(w.initial.q),"One source per sampled prefix")
    # One source can contribute multiple windows to a batch. It cannot have
    # several parents, labels or pool memberships.
    unique={row.slot:row for row in lineage}
    check(all(unique[r.slot]==r for r in lineage),"Inconsistent source")
    allow_fit(list(unique.values()),"A_fit" if w.initial.skill<2 else "B_old_fit")
    trainable={id(p) for p in dynamics.parameters() if p.requires_grad}
    check(trainable and trainable=={id(p) for g in optimizer.param_groups for p in g["params"]},
          "Only the transition network may change")
    optimizer.zero_grad(set_to_none=True)
    parts,summary=objective(actors,fk,dynamics,w,recorded)
    loss=sum(parts.values())
    check(torch.isfinite(loss),"Nonfinite dynamics objective")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dynamics.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return {k:float(v.detach()) for k,v in parts.items()},summary
