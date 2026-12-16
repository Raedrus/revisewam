"""Finite supported conditional revisions and exact decision diagnostics (§7–8).

A bound here applies to a predicted comparison with fixed support and payoff.
It never evaluates a physical outcome or authorizes deployment.
"""
from dataclasses import dataclass
from itertools import combinations
from math import factorial
import torch
from training.revision_v2.contracts import check


def probability(x):
    check(isinstance(x,torch.Tensor) and x.is_floating_point() and x.ndim>=1 and
          torch.isfinite(x).all() and (x>=0).all() and (x<=1).all(), 'Invalid probability')


def distribution(x):
    probability(x)
    check(x.size(-1)>0 and torch.allclose(x.sum(-1),torch.ones_like(x[...,0]),atol=1.e-6,rtol=0),
          'Missing or unnormalized support')


def tilt(prior,potential):
    """Exponential reweighting with no fabricated mass and exact zero-branch parity."""
    distribution(prior)
    check(prior.shape==potential.shape and prior.device==potential.device and
          torch.isfinite(potential).all(),'Invalid potential')
    support=prior>0
    logprior=prior.masked_fill(~support,1).log().masked_fill(~support,-torch.inf)
    value=(logprior+potential).softmax(-1)
    check(torch.isfinite(value).all() and torch.equal(value>0,support),
          'Tilt changes support or underflows')
    equal=potential.masked_fill(~support,-torch.inf).amax(-1,True)==potential.masked_fill(
        ~support,torch.inf).amin(-1,True)
    # Return the stored prior bit-for-bit without killing gradients at zero initialization.
    return torch.where(equal,prior.detach()+(value-value.detach()),value)


@dataclass(frozen=True)
class Factors:
    s: torch.Tensor    # [..., actions]
    p: torch.Tensor    # [..., actions, coarse]
    r: torch.Tensor    # [..., actions, coarse, refined]
    q: torch.Tensor    # same as r, joint placement probability
    basis: str         # versioned joint dictionary and continuation

    def __post_init__(self):
        check(self.basis and self.s.shape==self.p.shape[:-1] and
              self.p.shape==self.r.shape[:-1] and self.r.shape==self.q.shape,
              'Mismatched action or dictionary dimensions')
        probability(self.s)
        distribution(self.p)
        distribution(self.r)
        probability(self.q)

    def values(self):
        return self.s*(self.p*(self.r*self.q).sum(-1)).sum(-1)


def bounded_change(p,h,q):
    distribution(p)
    distribution(h)
    probability(q)
    check(p.shape==h.shape==q.shape and torch.equal(p>0,h>0),'Unsupported state change')
    active=p>0
    d=h-p
    centered=q-(p*q).sum(-1,True)
    signed=(d*centered).sum(-1)
    span=q.masked_fill(~active,-torch.inf).amax(-1)-q.masked_fill(~active,torch.inf).amin(-1)
    safe=p.masked_fill(~active,1.)
    chi=(d.square()/safe).sum(-1)
    var=(p*centered.square()).sum(-1)
    tv=.5*d.abs().sum(-1)
    kl=(h*(h.masked_fill(~active,1.).log()-safe.log())).sum(-1).clamp_min(0.)
    bound=torch.minimum(span*tv,torch.sqrt(chi*var))
    return signed,bound,kl,span


def common(before,after):
    check(before.basis==after.basis and before.q.shape==after.q.shape and
          torch.equal(before.p>0,after.p>0) and torch.equal(before.r>0,after.r>0),
          'Changed support, dictionary or continuation')


@torch.no_grad()
def explain(before,after,available):
    common(before,after)
    check(torch.equal(before.s,after.s) and torch.equal(before.q,after.q),
          'Hold scorer and transport fixed')
    check(available.dtype==torch.bool and available.shape==before.s.shape
          and available.any(-1).all(), 'No legal rival set')
    # Normalize in double for the diagnostic. Refuse to certify a numerical tie.
    def normalized(x):
        return x.double()/x.double().sum(-1,True)
    p,r,P,R=map(normalized,(before.p,before.r,after.p,after.r))
    s,q=before.s.double(),before.q.double()
    coarse=(r*q).sum(-1)
    d0,b0,kl0,_=bounded_change(p,P,coarse)
    d1,b1,kl1,_=bounded_change(r,R,q)
    old=s*(p*coarse).sum(-1)
    new=s*(P*(R*q).sum(-1)).sum(-1)
    delta0,delta1=s*d0,s*(P*d1).sum(-1)
    radius=s*(b0+(P*b1).sum(-1))
    check(torch.allclose(delta0+delta1,new-old,rtol=0,atol=1.e-12) and
          ((new-old).abs()<=radius+1.e-12).all(),'Broken revision accounting')
    i=old.masked_fill(~available,-torch.inf).argmax(-1,keepdim=True)
    k=new.masked_fill(~available,-torch.inf).argmax(-1,keepdim=True)
    margin=old.gather(-1,i)-old
    rival=available.clone().scatter_(-1,i,False)
    certified=(((margin>radius+radius.gather(-1,i)+1.e-10)|~rival).all(-1)&rival.any(-1))
    check(not (certified & (i!=k).squeeze(-1)).any(),'False retention')
    return dict(before=old,after=new,coarse=delta0,within=delta1,radius=radius,
                margin=margin,gain=(new-new.gather(-1,i)).masked_fill(~available,-torch.inf),
                incumbent=i.squeeze(-1),winner=k.squeeze(-1),certified=certified,
                conditional_kl=kl1,joint_kl=kl0+(P*kl1).sum(-1),rivals=rival)


@torch.no_grad()
def shapley(before,after,incumbent,challenger,*,compatible):
    """16 comparable hybrids. Attribution of the score margin, never a fault label."""
    common(before,after)
    check(compatible is True and before.s.ndim==1 and
          0<=incumbent<len(before.s) and 0<=challenger<len(before.s)
          and incumbent!=challenger,'Unidentified hybrids or comparison')
    names=('s','p','r','q')
    scores={}
    for mask in range(16):
        factors=[getattr(after if mask&(1<<j) else before,name).double()
                 for j,name in enumerate(names)]
        value=Factors(*factors,before.basis).values()
        scores[mask]=value[challenger]-value[incumbent]
    terms={}
    for j,name in enumerate(names):
        delta=0.
        for mask in range(16):
            if mask&(1<<j):continue
            k=mask.bit_count()
            delta=delta+factorial(k)*factorial(3-k)/24*(scores[mask|(1<<j)]-scores[mask])
        terms[name]=delta
    check(torch.allclose(sum(terms.values()),scores[15]-scores[0],atol=1.e-12,rtol=0),
          'Inconsistent attribution')
    return terms
