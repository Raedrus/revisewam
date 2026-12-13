"""Array-only routing. Neither example identities nor environment descriptors are arguments."""
import math
import numpy as np
from .protocol import require,EXPERTS,ROUTES


def distances(q,keys):
    require(keys.ndim==2 and q.shape==(keys.shape[1],) and np.isfinite(q).all() and
            np.isfinite(keys).all(),"Invalid input")
    return ((keys-q)**2).sum(axis=1)


def gallery(banks):
    practice=banks[0,12]["keys"][24:].copy()
    old=np.concatenate([banks[0,c]["keys"][:24] for c in (-12,12,32)])
    require(practice.shape==(6,12288) and old.shape==(72,12288),"Bank size")
    for (s,c),b in banks.items():
        require(np.array_equal(b["keys"][24:],practice) and
                np.array_equal(b["keys"],banks[0,c]["keys"]),"Different query keys")
    return old,practice


def validate(table):
    require(set(table)=={"keys","errors","radius"},"Unexpected field")
    keys,err,r=table["keys"],table["errors"],table["radius"]
    require(keys.shape==(12,12288) and err.shape==(12,3,3) and r.shape==() and
            all(np.isfinite(x).all() and x.dtype==np.float64 for x in table.values()) and
            0<=r<=4 and err.min()>=0 and err.max()<=1,"Table mismatch")


def closest(q,keys,errors,alt=False):
    d=distances(q,keys)
    cut=sorted(d)[2] if alt else np.partition(d,2)[2]
    inner=np.flatnonzero(d<cut)
    ties=np.flatnonzero(d==cut)
    w=(3-len(inner))/len(ties)
    def mean(v):
        return (math.fsum(v[i] for i in inner)+w*math.fsum(v[i] for i in ties))/3
    return np.array([[mean(errors[:,s,k]) for k in range(3)] for s in range(3)])


def choose(q,old,practice,table,alt=False):
    validate(table)
    dp=float(distances(q,practice).min())
    dh=float(distances(q,old).min())
    accepted=dp<=table["radius"] and dp<dh
    order=slice(None,None,-1) if alt else slice(None)
    loss=closest(q,table["keys"][order],table["errors"][order],alt)
    result={}
    for s,err in enumerate(loss):
        source=EXPERTS[int(np.argmin(err))]
        use=[source,"matched_knn","primary",source,"reuse_forecast"]
        route={k:(v if accepted or k=="local_only" else "v3") for k,v in zip(ROUTES,use)}
        result[str(s)]=dict(loss=err.tolist(),routes=route)
    return dict(practice=dp,archive=dh,accepted=bool(accepted),seeds=result)
