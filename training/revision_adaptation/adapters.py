"""G-only linear corrections and sensor-only banks. No scene, grading or disk arguments."""
import math
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_encoders import features as enc
from training.revision_study.fit import named_hashes
from training.revision_stage2.predict import load_panel
from .protocol import require,COMMANDS,RETRIEVE,RIDGE,LIMITS


def load_frozen():
    import cv2
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    enc.configure("cuda")
    panel=load_panel()
    net=enc.vit()
    enc.extract(net,torch.zeros(2,3,128,128))
    return panel,net


def fingerprint(panel,net):
    require(not net.training and all(not p.requires_grad and p.grad is None for p in net.parameters()),"Encoder update")
    for k,e in panel.items():
        require(e.teacher.seed==k,"Crossed seed")
        e.assert_frozen()
    return dict(dino=named_hashes(net),models={str(s):dict(teacher=e.teacher.hashes(),
                incumbent=named_hashes(e.models["incumbent"])) for s,e in panel.items()})


def join_views(a,b):
    def norm(v):
        v=np.asarray(v,dtype=np.float64).reshape(-1)
        n=np.linalg.norm(v)
        require(np.isfinite(n) and n>0,"Unusable view")
        return v/n
    return np.r_[norm(a),norm(b)]/math.sqrt(2)


def dino(net,ws,wr):
    grid=F.avg_pool2d(enc.extract(net,torch.stack([ws,wr]))[0],4)
    require(grid.shape==(2,384,4,4),"DINO grid")
    return join_views(*grid.numpy())


def coord(e,ws,wr):
    g=e.models["incumbent"]
    return join_views(g.pickup_enc(ws[None]).numpy(),g.wrist_enc(wr[None]).numpy())


def solve(f,e,weights):
    f,e,w=[np.asarray(z,dtype=np.float64) for z in (f,e,weights)]
    require(f.ndim==2 and e.shape==(len(f),4) and w.shape==(len(f),) and (w>0).all(),"Solver shapes")
    a=np.sqrt(w)[:,None]
    x,y=a*f,a*e
    k=x@x.T
    reg=k+LIMITS["penalty"]*np.eye(len(x))
    l=np.linalg.cholesky(reg)
    dual=np.linalg.solve(l.T,np.linalg.solve(l,y))
    W=x.T@dual
    pred=f@W
    independent=(f@x.T)@np.linalg.solve(reg,y)
    require(np.isfinite(W).all() and np.allclose(pred,independent,rtol=1e-8,atol=1e-8),"Dual readback")
    if f.shape[1]==1:
        require(np.allclose(W[0],(e*w[:,None]).sum(0)/(w.sum()+.1),atol=1e-10,rtol=1e-10),"Bias check")
    return W,dict(n=len(x),dimension=f.shape[1],parameters=W.size,total_weight=float(w.sum()),
             edf=float(np.trace(np.linalg.solve(reg,k))),max_delta=float(abs(pred-independent).max()),
             residual_mse=float(np.mean((pred-e)**2)),norm=float(np.linalg.norm(W)))


def neighbors(query,bank,values,k=3):
    require(bank.ndim==2 and query.shape==(bank.shape[1],) and values.shape==(len(bank),4)
            and len(bank)>=k and k>0,"Donor contract")
    d=((bank.astype(np.float64)-query)**2).sum(1)
    require(np.isfinite(d).all() and np.isfinite(values).all(),"Nonfinite gallery")
    cut=np.partition(d,k-1)[k-1]
    lt=d<cut
    eq=d==cut
    w=(lt.astype(float)+eq*((k-lt.sum())/eq.sum()))/k
    keep=np.flatnonzero(w>0)
    y=np.array([math.fsum(float(w[i])*float(values[i,j]) for i in keep) for j in range(4)])
    return y,[(int(i),float(w[i]),float(d[i])) for i in keep]


def design(name,d,c):
    if name=="bias":
        return np.ones(1)
    return np.r_[c if name=="coord" else d,1.]


def build_bank(d,c,y,g):
    require(d.shape==(30,12288) and c.shape==(30,80) and g.shape==y.shape==(30,4),"Training rows")
    bank=dict(keys=d,values=y)
    assignments=[neighbors(v,y[:24],g[:24],1) for v in y[24:]]
    bank["reuse"]=np.vstack([g[:24],*[x[0] for x in assignments]])
    stats={}
    for name in RIDGE:
        ids=np.arange(24,30) if name=="no_replay" else np.arange(24 if name=="archive_only" else 30)
        x=np.stack([design(name,d[i],c[i]) for i in ids])
        w=np.where(ids<24,LIMITS["old_weight"],1.)
        bank[name],stats[name]=solve(x,y[ids]-g[ids],w)
    return bank,stats,[x[1] for x in assignments]


def estimate(bank,base,d,c,alt=False):
    require(set(bank)=={"keys","values","reuse",*RIDGE},"Unexpected bank fields")
    values,donors={},{}
    for name in RETRIEVE:
        count=24 if name=="archive_knn" else 30
        labels=bank["reuse" if name=="reuse_forecast" else "values"][:count]
        keys=bank["keys"][:count]
        y,indices=neighbors(d,keys,labels)
        if alt:
            rev,_=neighbors(d,keys[::-1],labels[::-1])
            require(np.array_equal(y,rev),"Index dependence")
            distances=np.array([np.sum((k-d)**2) for k in keys])
            radius=sorted(distances)[2]
            low=labels[distances<radius]
            avg=(low.sum(0)+(3-len(low))*labels[distances==radius].mean(0))/3
            require(np.allclose(y,avg,rtol=1e-10,atol=1e-10),"Brute retrieval")
        values[name]=torch.tensor(y,dtype=base.dtype)
        donors[name]=indices
    for name in RIDGE:
        x=design(name,d,c)
        residual=x@bank[name]
        if alt:
            require(np.allclose(residual,(x[:,None]*bank[name]).sum(0),atol=1e-8,rtol=1e-8),"Linear readback")
        values[name]=base+torch.tensor(residual,dtype=base.dtype)
    require(all(torch.isfinite(v).all() for v in values.values()),"Invalid forecast")
    return values,donors
