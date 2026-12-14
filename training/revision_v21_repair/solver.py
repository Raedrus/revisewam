"""No assignment tags reach the numerical predictor. Groups only define held-out folds."""
import math
import numpy as np
from training.revision_v2.contracts import check
from .kernel import xy, local

def reg(x,y):
    center=x.mean(0)
    scale=x.std(0).clip(.01)
    z=(x-center)/scale
    slope=np.linalg.solve(z.T@z+np.eye(2),z.T@(y-y.mean()))/scale
    return np.r_[y.mean()-slope@center,slope]

def train(samples,widths):
    x=np.stack([r['x'] for r in samples])
    y=np.array([r['target'] for r in samples])
    parents=np.array([r['group'] for r in samples])
    coords=np.stack([xy(z) for z in x])
    pred={k:np.zeros(len(y)) for k in ['prior','mean','ridge',*widths]}
    check(len(set(parents))>=2,'No independent folds')
    for g in sorted(set(parents)):
        fit=parents!=g
        pred['mean'][~fit]=y[fit].mean()
        pred['ridge'][~fit]=np.c_[np.ones((~fit).sum()),x[~fit]]@reg(x[fit],y[fit])
        distance=np.square(coords[~fit,None,:]-coords[fit]).sum(-1)
        for h in widths:
            w=np.exp(-distance/(2*h*h))
            pred[h][~fit]=(w@y[fit])/(1+w.sum(1))
    err={k:float(np.abs(est-y).mean()) for k,est in pred.items()}
    best=min(widths,key=err.get)
    replica=reproduce(samples,widths)
    check(best==replica['best'] and max(abs(err[h]-v) for h,v in replica['error'].items())<1e-9,'Reproduction error')
    model=dict(h=best,x=coords.tolist(),y=y.tolist())
    return model,dict(n=len(y),parents=len(set(parents)),cv={str(k):v for k,v in err.items()},
               mean=float(y.mean()),ridge=reg(x,y).tolist(),independent=replica)

def reproduce(samples,widths):
    # Independent literal calculation excludes every sibling, including the query.
    def estimate(i,h):
        a=samples[i]
        denominator=1.
        numerator=0.
        for b in samples:
            if a['group']==b['group']:continue
            dx=(a['x'][0]-b['x'][0])*960/18
            dy=(a['x'][1]-b['x'][1])*160
            k=math.exp(-(dx*dx+dy*dy)/(2*h*h))
            denominator+=k
            numerator+=k*b['target']
        return numerator/denominator
    err={h:sum(abs(estimate(i,h)-a['target']) for i,a in enumerate(samples))/len(samples) for h in widths}
    return dict(best=min(widths,key=err.get),error=err)
