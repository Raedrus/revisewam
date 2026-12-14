"""Finite candidate authority and survival-consistent task value."""
import torch
from torch.nn import functional as F
from training.revision_v2.contracts import PickupV2,check


def intents(seed=None):
    normal=[PickupV2(x,13) for x in (-12,0,12,32)]
    if seed is None:
        return normal
    sobol=torch.quasirandom.SobolEngine(2,scramble=True,seed=seed)
    x=sobol.draw(12).double().tolist()
    result=normal+[PickupV2(-12+44*a,13+4*b) for a,b in x]
    check(len(set((r.x,r.z) for r in result))==16,"Duplicate continuous candidate")
    return result


def remaining(factors,completed=0):
    """If opening already succeeded, charge only W and S. After W only S remains."""
    check(factors.shape[-1]==3 and completed in (0,1,2) and
          ((factors>=0)&(factors<=1)).all(),"Invalid conditional probabilities")
    return factors[...,completed:].prod(-1)


def success(transport,conditional,uncertainty,cost,risk=0.,price=0.):
    check(transport.shape==conditional.shape and transport.shape[-1]==3 and
          ((transport>=0)&(transport<=1)).all() and min(risk,price)>=0,"Survival probabilities")
    check(uncertainty.shape==cost.shape==transport.shape[:-1] and
          (uncertainty>=0).all() and (cost>=0).all(),"Invalid uncertainty or cost")
    return transport.prod(-1)*remaining(conditional)-risk*uncertainty-price*cost


def backup(transition,placed,continuation,uncertainty,cost,risk=0.,price=0.):
    """Mutually exclusive outcomes are failure, integrated PLACE, continuation."""
    check(transition.shape[:-1]==placed.shape==continuation.shape==uncertainty.shape==cost.shape and
          transition.shape[-1]==3 and min(risk,price)>=0,"Successor dimensions")
    check(torch.isfinite(transition).all() and (transition>=0).all() and
          torch.allclose(transition.sum(-1),torch.ones_like(placed),atol=1.e-6),"Invalid outcomes")
    check(((placed>=0)&(placed<=1)&(continuation>=0)&(continuation<=1)).all() and
           (uncertainty>=0).all() and (cost>=0).all(),"Invalid value")
    return transition[...,1]*placed+transition[...,2]*continuation-risk*uncertainty-price*cost
