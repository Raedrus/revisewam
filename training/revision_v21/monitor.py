"""Bounded causal revision signals and a versioned change detector."""
from dataclasses import dataclass
import math
import numpy as np
from training.revision_v2.contracts import check


def representation(old,nested,outcome):
    check(0<=old<=1 and 0<=nested<=1 and type(outcome) is bool,"Invalid paired probabilities")
    return (1+(old-float(outcome))**2-(nested-float(outcome))**2)/2


@dataclass(frozen=True,slots=True)
class ForecastReceipt:
    record: str
    version: str
    issued: int
    source_end: int
    channel: str

    def __post_init__(self):
        check(0<self.source_end<self.issued and self.record and self.version,"Future information in forecast")


class Monitor21:
    """No lifetime false-alarm assurance. An incomplete block suspends that channel."""
    def __init__(self,version,nulls,threshold,grid=12):
        check("availability" in nulls and all(0<t<1 for t in nulls.values()) and
             threshold>1 and grid==12,"Monitor calibration")
        self.version=version
        self.threshold=threshold
        self.nulls=dict(nulls)
        self.grid=np.linspace(0.,.8,grid)
        self.m={k:np.zeros(grid) for k in nulls}
        self.suspended=set()
        self.consumed=set()
        self.last=0
        self.alarm=None

    def block(self,block_id,forecast,observed,scores):
        check(self.alarm is None and block_id not in self.consumed and set(scores)==set(self.nulls) and
              set(forecast)==set(scores),"Stale or incomplete monitor input")
        check(all(type(f) is ForecastReceipt and f.channel==k and f.record==block_id and
                  f.version==self.version and self.last<f.issued<observed for k,f in forecast.items()),
                  "Predictions must precede observations")
        check(all(v is None or 0<=v<=1 for v in scores.values()) and scores["availability"] is not None,
              "Missingness channel required")
        self.consumed.add(block_id)
        self.last=observed
        run={}
        for k,x in scores.items():
            if x is None:
                self.suspended.add(k)
                run[k]=None
                continue
            t=self.nulls[k]
            self.m[k]=(self.m[k]+1)*(1+self.grid*(x-t)/t)
            run[k]=float(np.mean(self.m[k]))
        crossing=sorted(k for k,x in run.items() if x is not None and x>=self.threshold)
        if crossing:
            self.alarm=block_id
        return dict(block=block_id,crossing=crossing,means=run,suspended=sorted(self.suspended),
              conditional_arl_floor=None if self.suspended else self.threshold/len(self.nulls),
              units="eligible independent blocks, conditional on valid nulls")
