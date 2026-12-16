"""Independent, nonparametric correction of predicted hold probabilities at fixed support.

The memory sees only a public intent, the frozen forecast, and a token assigned by the
same frozen reader to the measured hand. It knows no fixture, success label, time or pose.
It is never written by the live evaluation controller.
"""
from dataclasses import dataclass
import numpy as np
import torch
from training.revision_v22.revision import distribution,tilt
from training.revision_v22.contracts import check
from .models import marginal

STRENGTH=4.


@dataclass(frozen=True)
class Experience:
    action:int
    forecasts:tuple
    observed:tuple

    def __post_init__(self):
        check(type(self.action) is int and 0<=self.action<7 and
              type(self.forecasts) is type(self.observed) is tuple and
              len(self.forecasts)==len(self.observed)==3,'Invalid sensor feedback')
        for p,c in zip(self.forecasts,self.observed,strict=True):
            check(type(p) is tuple and 2<=len(p)<=4 and type(c) is int and 0<=c<len(p),'No foreign fields')
            distribution(torch.tensor(p,dtype=torch.float64))


def adjust(p,hits):
    """Posterior mean of new evidence with a four-observation Dirichlet prior at p."""
    distribution(p)
    check(p.shape==hits.shape and not hits.requires_grad and not p.requires_grad
          and (hits>=0).all() and torch.isfinite(hits).all(),'Incompatible codebook')
    if not hits.any():return p
    # Exact zero support must stay zero. Excluded mass cannot be borrowed from another cell.
    valid=p>0
    original=p.double()
    delta=torch.log1p(torch.where(valid,hits.double()/(STRENGTH*original.masked_fill(~valid,1)),0.))
    return tilt(original,delta).to(p.dtype)


def count_only(experiences,sizes):
    check(all(type(x) is Experience for x in experiences),'Wrong role or packet')
    out=[torch.zeros(7,n,dtype=torch.float64) for n in sizes]
    for x in experiences:
        for h,p,j in zip(out,x.forecasts,x.observed,strict=True):
            check(h.shape[1]==len(p),'Wrong model')
            h[x.action,j]+=1
    return out


def brier(p,c):
    y=torch.zeros_like(p)
    y[c]=1.
    return float((p-y).square().sum())


def learn(experiences,sizes):
    """Freeze a correction only on repeat-supported commands with lower cross-fitted loss."""
    check(len(sizes)==3,'All seeds required')
    counts=count_only(experiences,sizes)
    n=counts[0].sum(1).long().tolist()
    gains=[[] for _ in range(7)]
    for i,row in enumerate(experiences):
        rest=count_only(experiences[:i]+experiences[i+1:],sizes)
        delta=[]
        for old,h,c in zip(row.forecasts,rest,row.observed,strict=True):
            p=torch.tensor(old,dtype=torch.float64)
            new=adjust(p,h[row.action])
            delta.append(brier(p,c)-brier(new,c))
        gains[row.action].append(delta)
    active=[]
    for i in range(7):
        eligible=(n[i]>=3 and bool((np.mean(gains[i],axis=0)>0).all()) and
                  int((np.mean(gains[i],axis=1)>0).sum())*2>n[i])
        active.append(eligible)
        if not eligible:
            for h in counts:h[i].zero_()
    return dict(samples=n,active=active,loo=gains,counts=[h.tolist() for h in counts],strength=STRENGTH)


def correction(member,forecast,counts):
    """At the actual comparison boundary replace only p. Never mutate the actor or score head."""
    p=torch.tensor(forecast['distribution'],dtype=torch.float32)
    hits=torch.tensor(counts,dtype=torch.float64)
    newer=adjust(p,hits)
    value=marginal(torch.tensor(forecast['survival']),newer,torch.tensor(forecast['dictionary_payoff']))
    before=member.actions['world'].clone()
    check(torch.allclose(before,torch.tensor(forecast['scores']['world']),rtol=0,atol=1.e-6),
          'Unbound upstream prediction')
    same=hits.sum(1)==0
    value[same]=before[same]
    check(torch.equal(newer[same],p[same]),'Unsupported command changed')
    member.actions['world']=value
    forecast.update(before=p.tolist(),distribution=newer.tolist(),original=before.tolist())
    forecast['scores']['world']=value.tolist()
    return forecast
