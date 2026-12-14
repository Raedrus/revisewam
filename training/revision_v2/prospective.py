"""Evidence-only prospective monitoring helpers for separately authorized streams.

These operations do not enroll any live stream. The current K=0 archive and
selection cohorts are never treated as new repair or verification opportunities.
"""
from dataclasses import dataclass
from statistics import mean
import numpy as np
from .contracts import check
from .monitor import BlockMonitor,CHANNELS,Prediction,brier
from .readouts import logistic
from .feedback import Events


@dataclass(frozen=True,slots=True)
class Reference:
    version: str
    policy: str
    groups: frozenset
    last: int
    reports: tuple


@dataclass(frozen=True,slots=True)
class Calibration:
    model: str
    policy: str
    prohibited: frozenset
    earliest: int
    bounds: dict
    minimum: int
    block: int

    def new(self,version,policy,groups,created):
        check(version==self.model and policy==self.policy,"Reference does not match deployment")
        check(not self.prohibited.intersection(groups) and self.earliest<created,"Reused or future reference")
        return BlockMonitor(version,self.bounds,self.minimum,self.block)


def calibrate(reference,minimum,block,margins,advantage):
    check(type(reference) is Reference and reference.groups and len(reference.reports)>=block,
          "No clean reference")
    check(0<minimum<=block and 0<=advantage<=1 and set(margins)==set(CHANNELS),
          "Explicit per-channel settings required")
    limits={}
    for k in CHANNELS:
        observed=[r[k] for r in reference.reports if r[k] is not None]
        check(all(0<=x<=1 for x in observed) and 0<=margins[k]<=1,"Monitor support")
        # A missing reference disables that alarm. A missing live signal remains unknown.
        bound=1. if len(observed)<minimum else min(1.,mean(observed)+margins[k])
        limits[k]=max((1.+advantage)/2,bound) if k=="representation" else bound
    return Calibration(reference.version,reference.policy,reference.groups,reference.last,limits,minimum,block)


@dataclass(frozen=True,slots=True)
class PastRows:
    version: str
    inputs: np.ndarray
    extra_hand: np.ndarray
    labels: np.ndarray
    groups: tuple
    available: tuple


class Nested:
    """Code+fixture+action/control versus the same columns plus frozen hand evidence."""
    def __init__(self,past,c,cutoff):
        check(type(past) is PastRows and len(past.labels)==len(past.inputs)==len(past.extra_hand)==
              len(past.groups)==len(past.available),"Nested history")
        check(len(set(past.groups))>=2 and max(past.available)<cutoff and c>0,"Unordered nested fit")
        check(set(np.unique(past.labels))=={0,1} and past.labels.ndim==1,"No outcome contrast")
        self.past=past
        self.c=c
        self.cutoff=cutoff
        self.groups=set(past.groups)

    def predict(self,old,hand,*,group,version,at):
        check(group not in self.groups and self.past.version==version and at>=self.cutoff,
              "Future leakage or incompatible nested predictors")
        p=self.past
        def normalized(x,z):
            check(x.shape[1:]==z.shape and np.isfinite(z).all() and np.isfinite(x).all(),"Feature schema")
            return (np.vstack([x,z])-x.mean(0))/np.maximum(x.std(0),1e-5)
        a=normalized(p.inputs,old)
        b=normalized(p.extra_hand,hand)
        n=len(p.labels)
        return tuple(float(logistic(X,np.arange(n),p.labels,np.array([n]),self.c)[0])
                     for X in (a,np.hstack((a,b))))


def scaled_error(pred,measured,scale,bound):
    if pred is None or measured is None:
        return None
    p,y,s=map(np.asarray,(pred,measured,scale))
    check(p.shape==y.shape==s.shape and np.all(s>0) and bound>0 and np.isfinite(p).all() and
          np.isfinite(y).all() and np.isfinite(s).all(),"Invalid observed effect")
    return min(1.,float(np.mean(((p-y)/s)**2))/bound)


def transport(predicted,observed):
    check(len(predicted)==3 and type(observed) is Events,"Transport signals")
    terms=[]
    for p,y in zip(predicted,(observed.lift,observed.carry_started,observed.arrival)):
        if y is None:
            break
        terms.append(brier(p,y))
        if not y:
            break
    return mean(terms) if terms else None


def execution(limits,timeout,early_open,withdrawal_error):
    check(all(x is None or type(x) is bool for x in (limits,timeout,early_open,withdrawal_error)),
          "Only observed flags")
    values=[x for x in (limits,timeout,early_open,withdrawal_error) if x is not None]
    return float(any(values)) if values else None


class CommandErrors:
    """One issued command and one measured successor per ID, with no teacher target path."""
    def __init__(self,version,units,bound):
        self.version=version
        self.units=units
        self.bound=bound
        self.pending=None
        self.last=-1
        self.values=[]

    def issue(self,version,tick,command_id,prediction):
        check(self.pending is None and tick==self.last+1 and version==self.version and command_id,
              "Missing action alignment")
        self.pending=tick,command_id,np.array(prediction,copy=True)

    def successor(self,tick,command_id,measurement):
        check(self.pending and self.pending[:2]==(tick-1,command_id),"Wrong measured successor")
        err=scaled_error(self.pending[2],measurement,self.units,self.bound)
        self.values.append(err)
        self.last=self.pending[0]
        self.pending=None

    def summary(self):
        check(self.pending is None,"Unobserved issued command")
        a=[v for v in self.values if v is not None]
        return mean(a) if a else None
