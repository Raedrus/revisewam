"""Fit-time labels are outside the rollout runtime."""
import torch
from torch.nn import functional as F
from training.revision_v2.contracts import check
from training.revision_v21.pools import allow_fit,detached
from .bridge import Span
from .temporal_bridge import EarlierJoints


def earlier_loss(net,bridge,span,observed,source):
    """Fit-only auxiliary term. observed is the last min(duration,9) *new* readings."""
    allow_fit([source],'B_old_fit')
    check(type(net) is EarlierJoints and type(span) is Span and span.initial.skill==bridge.skill==2,
          'Separate PLACE fit required')
    d=span.duration
    detached(observed,(min(d,9),9))
    check(torch.isfinite(observed).all(),'Bad sensor history')
    if d:
        n=min(d,5)
        check(torch.equal(observed[-n:],span.history[-n:]),'Mismatched endpoint')
    if d<=5:return None
    earlier=observed[:-5]
    features=bridge(span.initial)['features']
    pred=net(features,d,span.region)[0,-len(earlier):]
    scale=pred.new_tensor([.025]*7+[.003]*2)
    return F.smooth_l1_loss((pred-earlier)/scale,torch.zeros_like(pred))
