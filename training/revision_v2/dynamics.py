"""Individually masked objectives and frozen prediction-only paths."""
import torch
from torch.nn import functional as F
from .contracts import check


def mean_if_valid(pred,truth,valid,kind="mse"):
    """Select first. NaNs at unobserved checkpoints cannot poison a loss via zero times NaN."""
    check(valid.dtype==torch.bool and pred.shape[:valid.ndim]==valid.shape,"Mask shape")
    p=pred[valid]
    y=truth[valid]
    if p.numel()==0:
        return p.sum()
    check(torch.isfinite(p).all() and torch.isfinite(y).all(),"Nonfinite valid target")
    if kind=="event":
        return F.cross_entropy(p,y.long())
    check(p.shape==y.shape,"Target shape")
    if kind=="bce":
        check(((y==0)|(y==1)).all(),"Invalid class")
        return F.binary_cross_entropy_with_logits(p,y.to(p))
    check(kind=="mse","Unknown loss")
    return F.mse_loss(p,y.to(p))


def stage_events(logits,observed):
    """L, C|L, A|C, U|A, S|U. -1 marks a missing observation."""
    check(observed.shape==logits.shape and logits.shape[-1]==5,"Event count")
    check(((observed==-1)|(observed==0)|(observed==1)).all(),"Outcome")
    eligible=torch.ones_like(observed[...,0],dtype=torch.bool)
    losses={}
    for i,label in enumerate(("lift","carry_start","arrival","release","seat")):
        y=observed[...,i]
        mask=eligible & (y!=-1)
        losses[label]=mean_if_valid(logits[...,i],y,mask,"bce")
        eligible=eligible & (y==1)
    return losses


def transition_loss(model,x,goal,applied,target,valid):
    result=model(x,applied,goal)
    b,q,_,_=result["state"].split([64,9,9,1],-1)
    return dict(state=mean_if_valid(b,target["b"].detach(),valid["b"]),
                q=mean_if_valid(q*100,target["q"]*100,valid["q"]),
                tip=mean_if_valid(result["tip"]*10,target["tip"]*10,valid["tip"]),
                gap=mean_if_valid(result["gap"]*100,target["gap"]*100,valid["gap"]),
                event=mean_if_valid(result["event"],target["event"],valid["event"],"event"))


def forecast_loss(pred,cL,cA,okL,okA):
    return dict(lift=mean_if_valid(pred["lift"],cL.detach(),okL),
                delta=mean_if_valid(pred["delta"],(cA-cL).detach(),okL & okA),
                arrival=mean_if_valid(pred["arrival"],cA.detach(),okA))


def proper_preference(logits,pairs):
    # Pairs order a winner before a loser. Pair eligibility is checked in the loader.
    log_joint=F.logsigmoid(logits).sum(-1)
    if not pairs.numel():
        return log_joint[:0].sum()
    return F.softplus(log_joint[pairs[:,1]]-log_joint[pairs[:,0]]).mean()

