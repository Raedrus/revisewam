"""Conditional event learning from eligible sensor records in B only."""
from dataclasses import dataclass
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_v2.contracts import check
from .events import EventRecord21,VERSION


def targets(events,device="cpu"):
    rows=[]
    for e in events:
        check(type(e) is EventRecord21 and e.version==VERSION,"Require a sensor event record")
        entry=e.place_entry is not None and e.A.value is True
        o=e.O.value if entry else None
        w=e.W.value if o is True else None
        s=e.S.value if w is True else None
        y=e.Y.value if entry else None
        rows.append([float(x) if x is not None else float("nan") for x in (o,w,s,y)])
    return torch.tensor(rows,device=device,dtype=torch.float32).reshape(-1,4)


def validate(labels):
    check(labels.ndim==2 and labels.shape[1]==4,"Need O, W|O, S|OW and joint")
    known=~labels.isnan()
    check(((labels[known]==0)|(labels[known]==1)).all() and
          not (known[:,1]&(labels[:,0]!=1)).any() and not (known[:,2]&(labels[:,1]!=1)).any(),
          "Invalid downstream supervision")
    check(not ((labels[:,3]==1)&~(labels[:,:3]==1).all(1)).any() and
          not ((labels[:,3]==0)&(labels[:,:3]==1).all(1)).any(),"Joint contradiction")
    return known


@dataclass(frozen=True)
class Evidence:
    totals: tuple
    positives: tuple

    @classmethod
    def from_fit(cls,labels):
        valid=validate(labels)
        return cls(tuple(valid[:,:3].sum(0).tolist()),tuple((labels[:,:3]==1).sum(0).tolist()))

    @property
    def qualified(self):
        return tuple(0<a<n for n,a in zip(self.totals,self.positives,strict=True))

    def logits(self,raw):
        check(raw.ndim==2 and raw.shape[1]==3,"Three factor scores required")
        trained=raw.new_tensor(self.qualified,dtype=torch.bool)
        counts=raw.new_tensor(self.totals)
        pos=raw.new_tensor(self.positives)
        constant=torch.log((pos+.5)/(counts-pos+.5))
        return torch.where(trained,raw,constant)

    def probability(self,raw):
        return self.logits(raw).sigmoid().prod(-1)


def placement_loss(raw,labels,evidence,matched=(),rank_weight=.1,logit_penalty=0.):
    known=validate(labels)
    check(len(raw)==len(labels),"Lost B rows")
    logits=evidence.logits(raw)
    proper=[]
    for k in range(3):
        use=known[:,k]
        if use.any() and evidence.qualified[k]:
            z=logits[use,k]
            proper.append(F.binary_cross_entropy_with_logits(z,labels[use,k])+logit_penalty*z.square().mean())
    # Each matched edge must refer to two actual accepted executions from the
    # same training family. Unexecuted fixture swaps never enter this loss.
    logp=F.logsigmoid(logits)
    score=torch.cat([logp,logp.sum(-1,keepdim=True)],1)
    pairs=[]
    for i,j in matched:
        check(0<=i<len(raw) and 0<=j<len(raw) and i!=j,"Unmatched B trial")
        outcome=known[i]&known[j]&(labels[i]!=labels[j])
        if outcome.any():
            sign=labels[i,outcome]-labels[j,outcome]
            pairs.append(F.softplus(-sign*(score[i,outcome]-score[j,outcome])).mean())
    zero=raw.sum()*0.
    bce=torch.stack(proper).sum() if proper else zero
    ranking=torch.stack(pairs).mean() if pairs else zero
    return dict(loss=bce+rank_weight*ranking,bce=bce,ranking=ranking,pairs=len(pairs))


def expansion_loss(raw,code,labels,evidence,matched=(),std_floor=.2,strength=.01):
    check(code.shape==(len(labels),8),"K=1 code required")
    out=placement_loss(raw,labels,evidence,matched)
    use=labels[:,:3].isfinite().any(1)
    variation=code.sum()*0.
    if use.sum()>1:
        std=(code[use,4:].var(0,unbiased=False)+1e-5).sqrt()
        variation=F.relu(std_floor-std).mean()
    out.update(loss=out["loss"]+strength*variation,variance=variation)
    return out


def observed_pairs(first,second,limits):
    """Use real pre-entry observations. Fit tolerances on independent repeats."""
    def dist(k):
        return float(np.abs(np.asarray(first[k],float)-np.asarray(second[k],float)).max())
    check(set(limits)=={"wrist","fingers","tip"} and all(np.isfinite(x) and x>=0 for x in limits.values()),
          "Invalid matching tolerance")
    check(first["group"]==second["group"] and first["slot"]!=second["slot"] and
          first["role"]==second["role"] and first["role"] in ("B_old_fit","B_new_fit"),
          "No independent cross-role pairing")
    return bool(first["entry"] and second["entry"] and all(dist(k)<=v for k,v in limits.items()))
