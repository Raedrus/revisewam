"""Shared option comparison. Prediction and motion execution use different state copies."""
from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import check, DEST, TICKS, PickupV2
from training.revision_v21.capability import Calibration
from .belief import IntentHead, binary
from .decision import Option, choose
from .events import SKILLS
from .revision import Factors, probability, distribution


@dataclass(frozen=True,slots=True)
class Ledger:
    remaining:int
    issued:tuple=(0,0,0)
    active:Option|None=None
    released:bool=False
    closed:bool=False

    def __post_init__(self):
        check(type(self.remaining) is int and self.remaining>=0 and len(self.issued)==3 and
              all(type(n) is int and 0<=n<=cap for n,cap in zip(self.issued,TICKS)),
              'Invalid motor budget')
        if self.active is not None:
            check(self.issued[SKILLS.index(self.active.skill)]>0,'No recorded invocation')

    def offers(self,panel):
        check(panel and len(set(panel))==len(panel) and all(type(a) is PickupV2 for a in panel),
              'Invalid intent set')
        options=[Option('GRASP',a) for a in panel]+[Option('CARRY'),Option('PLACE')]
        if self.active is not None:
            live=Option(self.active.skill,self.active.intent)
            check(live in options,'Cannot drop active intent')
            options[options.index(live)]=Option(live.skill,live.intent,True)
        return tuple(options)

    def veto(self,o,fresh):
        idx=SKILLS.index(o.skill)
        if self.closed or self.remaining==0 or self.issued[idx]>=TICKS[idx]:
            return 'exhausted'
        if self.released and not (o.resume and o.skill=='PLACE'):
            return 'post_release'
        if o.resume:
            if self.active is None or (self.active.skill,self.active.intent)!=(o.skill,o.intent):
                return 'abandoned'
        elif self.issued[idx] or not fresh:
            return 'already_used' if self.issued[idx] else 'stale_entry'
        return None

    def accepted(self,o,finish,release):
        check(self.veto(o,True) is None and type(finish) is type(release) is bool
              and (not release or o.skill=='PLACE'), 'Invalid transition')
        counts=list(self.issued)
        counts[SKILLS.index(o.skill)]+=1
        return Ledger(self.remaining-1,tuple(counts),None if finish else o,
                      self.released or release,False)


def describe(options,remaining,maximum,device):
    check(0<=remaining<=maximum and maximum>0,'Unbounded horizon')
    return torch.tensor([[*np.eye(3)[SKILLS.index(o.skill)],
              *(o.intent.normalized() if o.intent else (0.,0.)),*DEST,o.resume,remaining/maximum]
              for o in options],device=device,dtype=torch.float32)


def terminal_value(branch,placement,continuation,*,penalty=None):
    """Exclusive branch semantics, no transport double counting."""
    distribution(branch)
    probability(placement)
    probability(continuation)
    check(branch.shape==placement.shape+(3,) and continuation.shape==placement.shape,'Branch mismatch')
    value=branch[...,1]*placement+branch[...,2]*continuation
    if penalty is not None:
        check(penalty.shape==value.shape and penalty.isfinite().all() and (penalty>=0).all(),
              'Invalid risk cost')
        value=value-penalty
    return value


class OptionModel(nn.Module):
    """Route-fit only. Does not predict the restricted A distribution from task state."""
    def __init__(self):
        super().__init__()
        self.intent=IntentHead()
        self.legal=nn.Sequential(nn.Linear(74,64),nn.SiLU(),nn.Linear(64,1))
        self.direct=nn.Sequential(nn.Linear(74,64),nn.SiLU(),nn.Linear(64,1))
        self.world=nn.Sequential(nn.Linear(74+64,128),nn.SiLU(),nn.Linear(128,64+3+1+64))
        self.continuation=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,state,options,imagined):
        n,a,d=options.shape
        check(d==10 and state.shape==(n,64) and imagined.shape==(n,a,64),
              'Missing imagined effects')
        x=torch.cat((state[:,None].expand(n,a,64),options),-1)
        y=self.world(torch.cat((x,imagined),-1))
        delta,branch,duration,summary=y.split((64,3,1,64),-1)
        return dict(legal=self.legal(x).squeeze(-1),direct=self.direct(x).squeeze(-1),
                    successor=state[:,None]+delta,branch=branch,duration=F.softplus(duration.squeeze(-1)),
                    place=summary)


def route_loss(output,chosen,valid,branch,duration,successor,success,reference_value):
    """Only executed alternatives can supply labels. All absent evidence is masked."""
    check(chosen.ndim==1 and chosen.dtype==torch.long and len(chosen)==len(output['legal'])
          and ((chosen>=0)&(chosen<output['legal'].shape[1])).all(),'Malformed assigned action')
    i=torch.arange(len(chosen),device=chosen.device)
    get=lambda key:output[key][i,chosen]
    ok=branch>=0
    known=successor.isfinite().all(-1)
    d=duration.isfinite()
    losses={'entry':binary(get('legal'),valid),'direct':binary(get('direct'),success)}
    losses['branch']=F.cross_entropy(get('branch')[ok],branch[ok]) if ok.any() else get('branch').sum()*0.
    losses['duration']=F.smooth_l1_loss(get('duration')[d],duration[d]) if d.any() else get('duration').sum()*0.
    losses['next']=F.smooth_l1_loss(get('successor')[known],successor[known].detach()) if known.any() else get('successor').sum()*0.
    losses['continuation']=binary(reference_value(get('successor')).squeeze(-1),
                                  success.masked_fill(~(known & (branch==2)),torch.nan))
    return losses


def select(options,ledger,fresh,values,entry_logit,sigma,calibrations,physical,*,cost=0.):
    """Physical evidence and calibrated capability may veto, never dispatch."""
    n=len(options)
    check(len(physical)==n and values.shape==entry_logit.shape==sigma.shape==(n,)
          and sigma.isfinite().all() and (sigma>=0).all() and entry_logit.isfinite().all(),
          'Option evidence missing')
    probability(values)
    reasons=[]
    for i,o in enumerate(options):
        why=ledger.veto(o,fresh) or physical[i]
        limit=calibrations.get(o)
        if not why and (type(limit) is not Calibration or not limit.groups or
                        not limit.negatives or limit.false_accepts or
                        not limit.admitted(float(entry_logit[i].sigmoid()),float(sigma[i]),cost)):
            why='unsupported'
        reasons.append(why)
    scores=[None if reason else float(v) for reason,v in zip(reasons,values)]
    pick,name=choose(options,scores,reasons,terminal=ledger.closed or ledger.remaining==0)
    return dict(index=pick,skill=name,scores=scores,reasons=reasons)
