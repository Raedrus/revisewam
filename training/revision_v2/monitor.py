"""Prospective, blockwise discrepancy monitoring. Never updates model weights."""
from dataclasses import dataclass
from math import isfinite
from statistics import mean
from .contracts import check
from .feedback import Events

CHANNELS=("dynamics","forecast","score","representation","execution")


def brier(p,y):
    check(0<=p<=1 and y in (0,1),"Invalid probability pair")
    return (float(p)-int(y))**2


def representation(old,nested,y):
    return (1+brier(old,y)-brier(nested,y))/2


@dataclass(frozen=True,slots=True)
class Prediction:
    key: str
    version: str
    tick: int
    old: float | None
    nested: float | None
    release: float | None
    seat: float | None
    action_digest: str


class BlockMonitor:
    """One frozen policy per family, no in-sample fit or positive-part transform."""
    def __init__(self,version,limits,minimum,block):
        check(set(limits)==set(CHANNELS) and 1<=minimum<=block,"Monitor contract")
        check(all(0<=x<=1 for x in limits.values()),"Limit")
        self.version=version
        self.limits=dict(limits)
        self.minimum=minimum
        self.block=block
        self.history=[]
        self.seen=set()
        self.last=-1
        self.issued=None

    def issue(self,pred):
        check(type(pred) is Prediction and self.issued is None and pred.version==self.version
              and pred.tick>self.last and pred.key and pred.action_digest and pred.key not in self.seen,
              "Unordered or stale prediction")
        for p in (pred.old,pred.nested,pred.release,pred.seat):
            check(p is None or 0<=p<=1,"Invalid probability")
        self.seen.add(pred.key)
        self.issued=pred

    def observe(self,key,tick,action_digest,events,*,dynamics=None,forecast=None,execution=None):
        p=self.issued
        check(p and key==p.key and tick>p.tick and p.action_digest==action_digest,"Outcome mismatch")
        check(type(events) is Events and all(v is None or type(v) is bool for v in events.pack().values()),
              "Only observable events are accepted")
        chain=(events.lift,events.carry_started,events.arrival,events.opening,events.seat_given_opening)
        check(all(a is True or b is None for a,b in zip(chain,chain[1:])),"Ineligible downstream event")
        losses=[]
        if events.opening is not None and p.release is not None:
            losses.append(brier(p.release,events.opening))
        if events.seat_given_opening is not None and p.seat is not None:
            losses.append(brier(p.seat,events.seat_given_opening))
        if events.placement is not None and p.release is not None and p.seat is not None:
            losses.append(brier(p.release*p.seat,events.placement))
        r=None
        if events.placement is not None and p.old is not None and p.nested is not None:
            r=representation(p.old,p.nested,events.placement)
        metrics=dict(dynamics=dynamics,forecast=forecast,score=mean(losses) if losses else None,
                     representation=r,execution=execution)
        check(all(v is None or (isfinite(v) and 0<=v<=1) for v in metrics.values()),"Invalid residual")
        self.history.append(metrics)
        self.issued=None
        self.last=tick
        if len(self.history)%self.block:
            return None
        channels={}
        for k in CHANNELS:
            eligible=[x[k] for x in self.history[-self.block:] if x[k] is not None]
            avg=mean(eligible) if len(eligible)>=self.minimum else None
            channels[k]=dict(n=len(eligible),mean=avg,alarm=avg is not None and avg>self.limits[k])
        return channels
