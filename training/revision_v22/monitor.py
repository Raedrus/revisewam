"""Causal discrepancy detector. A crossing opens a comparison and never selects a repair."""
from dataclasses import dataclass,asdict
import math
import numpy as np
from training.revision_v21.monitor import representation
from .contracts import check,digest,serial
from .registry import sha

CHANNELS=('availability','transport','forecast','response','representation','execution')


def unit(x):
    return type(x) in (float,int) and 0<=x<=1


@dataclass(frozen=True,slots=True)
class Forecast:
    slot:str
    model:str
    source_end:int
    issued:int
    transport:float
    hold:tuple
    response:float
    nested:float
    execution:float

    def __post_init__(self):
        check(sha(self.slot) and sha(self.model) and 0<self.source_end<self.issued and
              all(map(unit,(self.transport,self.response,self.nested,self.execution))) and
              type(self.hold) is tuple and len(self.hold)>1 and all(map(unit,self.hold)) and
              abs(sum(self.hold)-1)<1.e-6,'Invalid prediction')


@dataclass(frozen=True,slots=True)
class Response:
    receipt:str
    observed:int
    transport:bool|None
    hold:int|None
    response:bool|None
    execution:bool|None


def discrepancy(f,y):
    check(type(y) is Response and type(f) is Forecast and y.receipt==digest(serial(asdict(f))) and
          y.observed>f.issued and all(type(x) in (bool,type(None))
          for x in (y.response,y.transport,y.execution)),'Unbound or future observation')
    def loss(p,z):return None if z is None else (p-float(z))**2
    # Multiclass Brier has range [0,2]. Only a measured supported class can score it.
    hold=None
    if y.hold is not None:
        check(y.transport is True and type(y.hold) is int and 0<=y.hold<len(f.hold),
              'No measured supported hold')
        hold=.5*sum((v-float(i==y.hold))**2 for i,v in enumerate(f.hold))
    nested=None if y.response is None else representation(f.response,f.nested,y.response)
    missing=any(x is None for x in (y.transport,y.hold,y.response,y.execution))
    return dict(availability=float(missing),transport=loss(f.transport,y.transport),forecast=hold,
                response=loss(f.response,y.response),representation=nested,
                execution=loss(f.execution,y.execution))


class Monitor:
    """Independent parent blocks. Incomplete channels stay suspended for this segment."""
    def __init__(self,model,reference,threshold,slots,*,conditional_nulls,segment,spent=()):
        check(sha(model) and sha(segment) and set(reference)==set(CHANNELS) and
              all(0<t<1 for t in reference.values()) and math.isfinite(threshold) and threshold>1
              and type(conditional_nulls) is bool,'Monitor must be prespecified')
        self.schedule=tuple((p,tuple(s)) for p,s in slots)
        ids=[k for p,s in self.schedule for k in s]
        check(ids and all(map(sha,ids)) and all(sha(p) and s for p,s in self.schedule)
              and len(ids)==len(set(ids)) and len(set(p for p,_ in self.schedule))==len(self.schedule)
              and not set(spent).intersection([*ids,*(p for p,s in self.schedule)]),
              'Repeated evidence')
        self.config=digest(serial([model,reference,threshold,self.schedule,conditional_nulls,segment]))
        self.model=model
        self.seen=set(spent)
        self.reference=dict(reference)
        self.threshold=threshold
        self.grid=np.linspace(.1,.8,12)
        self.suspended=set()
        self.wealth={ch:np.zeros(12) for ch in CHANNELS}
        self.nulls=conditional_nulls
        self.previous=self.config
        self.logs=[]
        self.last=0
        self.alarmed=False

    def observe(self,parent,observations):
        pos=len(self.logs)
        check(not self.alarmed and pos<len(self.schedule) and
              (parent,tuple(f.slot for f,y in observations))==self.schedule[pos],
              'Repeated, out of order or incomplete parent')
        check(all(f.model==self.model and f.issued>self.last for f,y in observations),
              'Incompatible or retroactive forecast')
        block=[discrepancy(f,y) for f,y in observations]
        values={}
        for ch in CHANNELS:
            xs=[x[ch] for x in block]
            values[ch]=None if None in xs else float(np.mean(xs))
        check(values['availability'] is not None and all(x is None or unit(x) for x in values.values()),
              'Unbounded signal')
        self.last=max(y.observed for _,y in observations)
        self.seen.update([parent,*self.schedule[pos][1]])
        scores={}
        for ch,x in values.items():
            if x is None:self.suspended.add(ch)
            if ch in self.suspended:
                scores[ch]=None
                continue
            theta=self.reference[ch]
            self.wealth[ch]=(1+self.wealth[ch])*(1+self.grid*(x-theta)/theta)
            scores[ch]=float(self.wealth[ch].mean())
        ranked=sorted((ch for ch,x in scores.items() if x is not None),key=lambda k:(-scores[k],k))
        crossing=[ch for ch in ranked if scores[ch]>=self.threshold]
        self.alarmed=bool(crossing)
        entry=dict(previous=self.previous,block=parent,last=self.last,ranking=ranked,crossing=crossing,
                   observations=digest(serial([(asdict(f),asdict(y)) for f,y in observations])),
                   means=values,statistics=scores,suspended=sorted(self.suspended),
                   conditional_arl_floor=self.threshold/len(CHANNELS) if self.nulls and not self.suspended else None)
        self.previous=digest(serial(entry))
        self.logs.append(entry)
        return entry
