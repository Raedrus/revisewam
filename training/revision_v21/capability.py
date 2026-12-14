"""Conservative option entry support. Group is the exchangeability unit."""
from dataclasses import dataclass
from collections import defaultdict
import math
import numpy as np
from training.revision_v2.contracts import check


@dataclass(frozen=True,slots=True)
class Calibration:
    rank: int
    groups: int
    cutoff: float
    negatives: int
    false_accepts: int

    def admitted(self,probability,uncertainty,weight):
        return bool(math.isfinite(self.cutoff) and 0<=probability<=1 and
             math.isfinite(uncertainty) and uncertainty>=0 and 1-probability+weight*uncertainty<=self.cutoff)


def calibrate(probs,uncertainty,valid,parents,epsilon,weight):
    check(0<epsilon<1 and np.isfinite(weight) and weight>=0,"Invalid calibration")
    scores=defaultdict(list)
    bad=[]
    for p,u,y,k in zip(probs,uncertainty,valid,parents,strict=True):
        check(0<=p<=1 and u>=0 and np.isfinite(u),"Invalid feasibility")
        if y is None:
            continue
        check(type(y) is bool,"Use verified sensor labels")
        score=1-p+weight*u
        if y:
            scores[k].append(score)
        else:
            bad.append(score)
    v=sorted(max(x) for x in scores.values())
    rank=math.ceil((len(v)+1)*(1-epsilon))
    threshold=v[rank-1] if rank<=len(v) else math.inf
    return Calibration(rank,len(v),float(threshold),len(bad),sum(float(x)<=threshold for x in bad))
