"""Deterministic cross-session retrieval. Matrices act on rows, never on labels for search."""
import numpy as np
from .common import require


def squared(x):
    x=np.asarray(x,dtype=float).reshape(len(x),-1)
    gram=x@x.T
    return np.maximum(gram.diagonal()[:,None]+gram.diagonal()[None,:]-2*gram,0)/x.shape[1]


def weights(d,indices,k):
    if len(indices)<k:
        raise ValueError("Insufficient support")
    w=np.zeros(len(d))
    if k==0:
        w[indices]=1/len(indices)
        return w
    cutoff=np.partition(d[indices],k-1)[k-1]
    closer=indices[d[indices]<cutoff]
    tied=indices[d[indices]==cutoff]
    w[closer]=1/k
    w[tied]=(k-len(closer))/(len(tied)*k)
    return w


def donor_matrix(i,eligible,session,ref):
    """Donors for a query and second-level support for each donor."""
    donors=np.flatnonzero(eligible & ref & (session!=session[i]))
    inner={int(j):donors[session[donors]!=session[j]] for j in donors}
    return donors,inner


def operators(dist,valid,session,stratum,ref):
    """Build linear contrasts. Query session and each donor's own session stay out."""
    n=len(valid)
    eye=np.eye(n)
    codes=("code0","code1","code2")
    names=["mean",*[f"{s}_{k}" for s in dist for k in (1,3)]]
    residual=[f"resid{s}_{k}_{method}" for s in range(3) for k in (1,3) for method in ("mean","start")]
    ops={key:np.zeros((n,n)) for key in names+residual}
    supported=np.zeros(n,bool)
    for i in np.flatnonzero(valid):
        donors,inner=donor_matrix(i,valid & (stratum==stratum[i]),session,ref)
        if len(donors)<3 or min(len(v) for v in inner.values())<3:
            continue
        supported[i]=True
        mean=weights(dist["start"][i],donors,0)
        ops["mean"][i]=eye[i]-mean
        for key,d in dist.items():
            for k in (1,3):
                ops[f"{key}_{k}"][i]=eye[i]-weights(d[i],donors,k)
        for s,code in enumerate(codes):
            for k in (1,3):
                qres=ops[f"{code}_{k}"][i]
                # Same query-excluded reference bank for all residual donors.
                dres=np.stack([eye[j]-weights(dist[code][j],inner[j],k) for j in donors])
                for method,pred in (("mean",mean),("start",eye[i]-ops[f"start_{k}"][i])):
                    ops[f"resid{s}_{k}_{method}"][i]=qres-pred[donors]@dres
    for op in ops.values():
        require(np.allclose(op.sum(1),0) and np.allclose(op.diagonal(),supported),"Invalid contrast")
        require(not np.any((op-eye*supported)[:,~ref]),"Development donor")
        require(not np.any((op-eye*supported)[session[:,None]==session]),"Session leakage")
    return ops,supported


def errors(ops,supported,y):
    """Absolute error for scalars, feature RMS for vectors. A Gram matrix avoids large repeats."""
    y=np.asarray(y,dtype=float).reshape(len(y),-1)
    gram=y@y.T/y.shape[1]
    out={}
    for key,w in ops.items():
        err=np.sqrt(np.maximum(0,np.sum((w@gram)*w,1)))
        err[~supported]=np.nan
        out[key]=err
    return out


def gain(ref,candidate):
    return float(1-candidate/ref) if ref>1e-10 else None


def passes(records):
    # records[split][k] = gain. Both development sessions must improve separately.
    for split,vals in records.items():
        if vals[1] is None or vals[3] is None or vals[3]<=0 or vals[1]<=0:
            return False
        if split in ("train","development") and vals[1]<.1:
            return False
    return set(records)=={"train","development","dev0","dev1"}
