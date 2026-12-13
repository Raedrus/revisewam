"""Small-sample readouts. No parameters are fitted."""
from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


def distance(features):
    x = np.asarray(features,dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Invalid features")
    return cdist(x.reshape(len(x),-1),x.reshape(len(x),-1))


def neighbors(d, studies, mode):
    n = len(studies)
    if d.shape!=(n,n) or not np.isfinite(d).all() or not np.allclose(d,d.T):
        raise ValueError("Invalid distance matrix")
    if mode not in ("leave_reset","other_study","within_study"):
        raise ValueError("Unknown split")
    same = np.equal.outer(studies,studies)
    mask = ~np.eye(n,dtype=bool)
    if mode=="other_study":
        mask &= ~same
    if mode=="within_study":
        mask &= same
    return mask


def assess(d, studies, y, mode):
    """Mean error over all exact ties. Random comparator is the analytic mean."""
    mask = neighbors(d,studies,mode)
    y = np.asarray(y,dtype=float)
    if not np.all(mask.any(axis=1)):
        return None
    i,j = np.where(np.triu(mask,1))
    delta = abs(y[i]-y[j])
    rho = None
    if len(i)>1 and np.ptp(delta)>0 and np.ptp(d[i,j])>0:
        rho = float(spearmanr(d[i,j],delta).statistic)
    details = []
    for k,candidates in enumerate(mask):
        indices = np.flatnonzero(candidates)
        close = indices[d[k,indices]==d[k,indices].min()]
        errors = abs(y-y[k])
        details.append(dict(i=k,neighbors=close.tolist(),nearest=float(errors[close].mean()),
                    median=float(abs(y[k]-np.median(y[indices]))),random=float(errors[indices].mean())))
    return dict(n=len(details),pairs=len(i),rho=rho,
                **{k:float(np.mean([v[k] for v in details])) for k in ("nearest","median","random")}),details


def concordance(scores,wins):
    """Fraction of distinct win/loss pairs ranked correctly, half credit for ties."""
    values = [0.5 if scores[i]==scores[j] else float((scores[i]>scores[j])==wins[i])
              for i,j in combinations(range(len(scores)),2) if wins[i]!=wins[j]]
    return float(np.mean(values)) if values else None
