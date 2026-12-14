"""Locate a useful new distinction without conditioning on reaching a later decision."""
from dataclasses import dataclass
from collections import defaultdict
from itertools import combinations
import numpy as np
from training.revision_v2.contracts import check


def by_parent(values,parents):
    units=defaultdict(list)
    for x,k in zip(values,parents,strict=True):
        check(np.isfinite(x),"Missing assigned effect")
        units[k].append(float(x))
    return {k:float(np.mean(v)) for k,v in units.items()}


def contrast(values,parents,seed=7421):
    units=by_parent(values,parents)
    check(len(units)>0,"No eligible contrast")
    v=np.asarray(list(units.values()))
    sample=np.random.default_rng(seed).choice(v,size=(10000,len(v)))
    return dict(estimate=float(v.mean()),groups=len(units),units=units,
                interval=np.quantile(sample.mean(1),[.025,.975]).tolist() if len(v)>1 else None)


def b_gain(truth,base,extended,parents):
    truth,base,extended=map(np.asarray,(truth,base,extended))
    check(truth.shape==base.shape==extended.shape==(len(parents),4),"Expected O, W, S and joint")
    result={}
    for j,k in enumerate(("opening","withdrawal","seating","joint")):
        use=np.isfinite(truth[:,j])
        y=truth[use,j]
        p,q=base[use,j],extended[use,j]
        check(np.isin(y,[0,1]).all() and ((0<=p)&(p<=1)&(0<=q)&(q<=1)).all(),"Invalid probability")
        result[k]=dict(known=len(y),denominator=len(truth),distinct=int(len(np.unique(y))),
               gain=contrast((y-p)**2-(y-q)**2,np.array(parents)[use]) if len(y) else None)
    return result


def a_gain(target,base,extended,fit_target,parents,intents,scale_floor=.01):
    """Pair only siblings. Compare within-action variation across independent parents."""
    y,p,q,train=map(np.asarray,(target,base,extended,fit_target))
    check(y.shape==p.shape==q.shape==(len(parents),4) and len(intents)==len(y),"Incomplete cohort")
    check(train.ndim==2 and train.shape[1]==4 and len(train)>1 and np.isfinite(train).all() and
          scale_floor>0,"Expected independent fit targets")
    scale=np.maximum(np.std(train,axis=0),scale_floor)
    keep=np.isfinite(y).all(1)
    check(np.isfinite(p[keep]).all() and np.isfinite(q[keep]).all(),"Missing target forecasts")
    def loss(d):
        return ((d/scale)**2).sum(axis=-1)
    main=loss(y[keep]-p[keep])-loss(y[keep]-q[keep])
    cells=defaultdict(list)
    for i in np.flatnonzero(keep):
        cells[(parents[i],tuple(intents[i]))].append(i)
    sibling=[]
    owners=[]
    parents_by_action=defaultdict(list)
    for key,ix in cells.items():
        g,u=key
        parents_by_action[u].append((g,np.mean((y-p)[ix],axis=0),np.mean((y-q)[ix],axis=0)))
    per_parent=defaultdict(list)
    for u,items in parents_by_action.items():
        for g,d0,d1 in items:
            per_parent[g].append((d0,d1))
    for g,items in per_parent.items():
        for (a,b),(c,d) in combinations(items,2):
            sibling.append(loss(a-c)-loss(b-d))
            owners.append(g)
    same=[]
    # Shared parents across pairs invalidate an IID pair interval.
    for items in parents_by_action.values():
        same.extend(float(loss(a-c)-loss(b-d)) for (_,a,b),(_,c,d) in combinations(items,2))
    return dict(total=len(y),visible=int(keep.sum()),scale=scale.tolist(),
        direct=contrast(main,np.asarray(parents)[keep]) if len(main) else None,
        paired_action=contrast(sibling,owners) if sibling else None,
        within_intent=dict(pairs=len(same),estimate=float(np.mean(same)) if same else None))


@dataclass(frozen=True,slots=True)
class FirstAttempt:
    parent: str
    match: str
    arm: str
    intent_set: str
    bundle: str
    success: bool | None
    selected: tuple
    reached: bool
    cost: int


def timing_effect(left,right):
    """Every paired assignment is charged, including no-entry and abstention."""
    check(len(left)>0 and len(left)==len(right),"Incomplete arms")
    def index(rows):
        check(all(type(r) is FirstAttempt and r.cost==1 for r in rows),"Only first attempts")
        out={r.match:r for r in rows}
        check(len(out)==len(rows) and len({r.arm for r in rows})==1 and
              len({r.bundle for r in rows})==1,"Duplicate assignments or changed bundle")
        return out
    a,b=index(left),index(right)
    check(set(a)==set(b) and left[0].arm!=right[0].arm,"Unmatched timing arms")
    delta=[]
    parents=[]
    different=Counterpart()
    for k,x in a.items():
        y=b[k]
        check((x.parent,x.intent_set)==(y.parent,y.intent_set),"Changed authority")
        delta.append(int(x.success is True)-int(y.success is True))
        parents.append(x.parent)
        different.record(x.selected,y.selected)
    return dict(n=len(delta),wins=delta.count(1),losses=delta.count(-1),
          unknown=[sum(r.success is None for r in rows) for rows in (left,right)],
          no_entry=[sum(not r.reached for r in rows) for rows in (left,right)],
          first_difference=dict(different.at),effect=contrast(delta,parents))


class Counterpart:
    def __init__(self):
        self.at=defaultdict(int)

    def record(self,x,y):
        for i,(a,b) in enumerate(zip(x,y)):
            if a!=b:
                self.at[str(i)]+=1
                return
        self.at["identical" if len(x)==len(y) else str(min(len(x),len(y)))]+=1


def switch_reason(before,after,support):
    a,b=np.asarray(before,dtype=float),np.asarray(after,dtype=float)
    keep=np.asarray(support,dtype=bool)
    check(a.shape==b.shape==keep.shape and a.ndim==1 and keep.any() and
          np.isfinite(a[keep]).all() and np.isfinite(b[keep]).all(),"Unsupported menu")
    i,j=[int(np.argmax(np.where(keep,z,-np.inf))) for z in (a,b)]
    d=b-a
    return dict(old=i,new=j,margin=float(a[i]-a[j]),differential=float(d[j]-d[i]),
                changed=bool(i!=j),strict=bool(i!=j and b[j]>b[i]),tie=bool(i!=j and b[j]==b[i]))
