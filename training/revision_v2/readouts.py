"""Grouped blind hand-information screen. No feature fit sees a held draw."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .contracts import check

ARMS=("old","width","shuffle","nested")


def z(x,train):
    return (x-x[train].mean(0))/np.maximum(x[train].std(0),1e-6)


def four_pc(patch,train):
    """Economy decomposition in sample space. No test-set centering."""
    x=patch-patch[train].mean(0)
    f=x[train]
    w,v=np.linalg.eigh(f@f.T)
    top=np.argsort(w)[::-1][:4]
    return (x@f.T)@(v[:,top]/np.sqrt(np.maximum(w[top],1e-10)))


def shift(rows,ids,seed):
    """A deterministic derangement of independent preparation units, never repeats."""
    rng=np.random.default_rng(seed)
    result=np.arange(len(rows))
    groups={}
    for i in ids:
        r=rows[i]
        g=groups.setdefault(r["layout"],{})
        p=g.setdefault((r["draw"],r["mode"]),{})
        check(r["repeat"] not in p,"Duplicate repeat")
        p[r["repeat"]]=i
    for layout,g in sorted(groups.items()):
        names=sorted(g)
        check(len(names)>=2,"No possible derangement")
        idx=rng.permutation(len(names))
        for x,y in zip(idx,np.roll(idx,1)):
            a,b=g[names[x]],g[names[y]]
            check(a.keys()==b.keys() and len(a)==2,"Mismatched repeat group")
            for rep,i in a.items():
                result[i]=b[rep]
    return result


def matrices(rows,train,test,seed,code,fixture,patch):
    check(not set(train).intersection(test),"Fold overlap")
    old=z(code,train)
    shared=np.column_stack((code,fixture))
    pc=four_pc(patch,train)
    shuffle=np.arange(len(rows))
    for block in (train,test):
        shuffle[block]=shift(rows,block,seed)[block]
    return {k:z(x,train) for k,x in dict(old=shared,width=np.column_stack([shared,old**2]),
          shuffle=np.column_stack([shared,pc[shuffle]]),nested=np.column_stack([shared,pc])).items()}


def logistic(x,train,y,test,C):
    check(len(train)>0 and C>0,"No training examples")
    t=y[train]
    if np.ptp(t)==0:
        return np.full(len(test),(1+t.sum())/(len(t)+2))
    x=x.astype(np.float64)
    X=x[train]
    def objective(w):
        a=X@w[1:]+w[0]
        loss=(np.logaddexp(0,a)-t*a).sum()+.5*(w[1:]@w[1:])/C
        e=expit(a)-t
        return loss,np.r_[e.sum(),X.T@e+w[1:]/C]
    fit=minimize(objective,np.zeros(x.shape[1]+1),jac=True,method="L-BFGS-B",
                 options=dict(maxiter=500,gtol=1e-7,ftol=1e-12))
    check(fit.success and np.isfinite(fit.x).all(),"Scorer convergence failure")
    return expit(x[test]@fit.x[1:]+fit.x[0])


def grouped(rows,code,fixture,patch,config,target="task"):
    N=len(rows)
    draws=np.asarray([r["draw"] for r in rows])
    y=np.array([float(r[target]) if r[target] is not None else np.nan for r in rows])
    known=np.isfinite(y)
    groups=np.unique(draws)
    if len(groups)<4 or known.sum()<8 or len(np.unique(y[known]))<2:
        return None
    code,fixture,patch=(np.asarray(a,dtype=np.float64) for a in (code,fixture,patch))
    check(code.shape==(N,4) and fixture.shape==(N,32) and patch.shape==(N,6144)
          and np.isfinite(patch).all(),"Readout evidence")
    out={k:np.full(N,np.nan) for k in ARMS}
    decisions=[]
    grid=config["C_grid"]
    seed=config["shuffle_seed"]
    def design(train,test,k):
        return matrices(rows,train,test,seed+k,code,fixture,patch)
    for outer in groups:
        fit=np.flatnonzero(draws!=outer)
        test=np.flatnonzero(draws==outer)
        if not known[test].any() or not known[fit].any():
            continue
        loss={arm:[] for arm in ARMS}
        for inner in groups[groups!=outer]:
            train=fit[draws[fit]!=inner]
            val=fit[draws[fit]==inner]
            X=design(train,val,int(outer)*100+int(inner)+1)
            train=train[known[train]]
            val=val[known[val]]
            if not len(train) or not len(val):
                continue
            for arm in ARMS:
                loss[arm].append([np.mean((logistic(X[arm],train,y,val,C)-y[val])**2) for C in grid])
        if not loss["old"]:
            return None
        all_x=design(fit,test,int(outer)*100)
        best={k:grid[int(np.argmin(np.mean(loss[k],0)))] for k in ARMS}
        for k in ARMS:
            out[k][test]=logistic(all_x[k],fit[known[fit]],y,test,best[k])
        decisions.append(dict(draw=int(outer),train_draws=[int(j) for j in groups if j!=outer],C=best))
    eligible=known & np.isfinite(out["old"])
    if not eligible.any():
        return None
    per=[]
    for g in groups:
        idx=eligible&(draws==g)
        if idx.any():
            per.append(dict(draw=int(g),n=int(idx.sum()),
                **{k:float(np.mean((a[idx]-y[idx])**2)) for k,a in out.items()}))
    return dict(n=int(eligible.sum()),by_draw=per,folds=decisions,
        loss={k:float(np.mean([r[k] for r in per])) for k in ARMS},
        better=sum(row["nested"]<row["old"] for row in per),
        predictions=[dict(slot=rows[i]["slot"],y=int(y[i]),**{k:float(out[k][i]) for k in ARMS})
                     for i in np.flatnonzero(eligible)])
