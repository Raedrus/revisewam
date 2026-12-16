"""Frozen A-only medoid support. Only actual paired codes can be representatives."""
from dataclasses import dataclass
import torch
from training.revision_v2.contracts import check,digest,serial
from training.revision_v21.pools import allow_fit,detached,verify_split
from training.revision_v21.relabel import HandExport, fingerprint, relabel


def signature(*tensors):
    return digest(b''.join(serial([list(t.shape),str(t.dtype)])+
                 t.detach().cpu().contiguous().numpy().tobytes() for t in tensors))


def medoids(x,n):
    """Deterministic farthest-first initialization followed by within-cell medoids."""
    check(0<n<=len(x) and torch.unique(x,dim=0).shape[0]>=n,'Sparse dictionary')
    D=torch.cdist(x.double(),x.double(),compute_mode='donot_use_mm_for_euclid_dist')
    idx=[int(D.sum(0).argmin())]
    while len(idx)<n:
        idx.append(int(D[:,idx].amin(1).argmax()))
    for _ in range(32):
        labels=D[:,idx].argmin(1)
        chosen=[]
        for k in range(n):
            rows=torch.where(labels==k)[0]
            check(rows.numel()>0,'Empty cell')
            chosen.append(int(rows[D[rows][:,rows].sum(0).argmin()]))
        if chosen==idx:
            return torch.as_tensor(idx,device=x.device),labels
        idx=chosen
    raise ValueError('Unstable dictionary')


def parents(records,rows):
    return len({records[i].parent for i in rows.tolist()})


@dataclass(frozen=True)
class Coarse:
    scale:torch.Tensor
    original:torch.Tensor
    indices:torch.Tensor
    cells:torch.Tensor
    provenance:str
    seal:str

    def check(self,records,old):
        order=digest(serial([(r.source,r.slot,r.parent) for r in records]))
        check(order==self.provenance and
              signature(self.scale,self.original,self.indices,self.cells,old)==self.seal,
              'Archive reorder, changed old codes or basis')


def seal_coarse(records,old,groups=4,min_parents=2):
    allow_fit(records,'A_fit')
    detached(old,(len(records),4))
    check(min_parents>=2,'Single-parent dictionary forbidden')
    scale=old.std(dim=0,unbiased=False).clamp_min(.01)
    idx,cells=medoids(old/scale,groups)
    for k in range(groups):
        check(parents(records,torch.where(cells==k)[0])>=min_parents,'Insufficient coarse coverage')
    original=old[idx].clone()
    return Coarse(scale,original,idx,cells,digest(serial([(r.source,r.slot,r.parent) for r in records])),
                  signature(scale,original,idx,cells,old))


@dataclass(frozen=True)
class Dictionary:
    old:Coarse
    pair:torch.Tensor       # [coarse, 2, 8], with masked duplicate for singletons
    scale:torch.Tensor
    valid:torch.Tensor
    seal:str

    def verify(self):
        check(signature(self.pair,self.scale,self.valid,self.old.original,self.old.scale)==self.seal,
              'Changed paired representatives')

    def targets(self,codes):
        self.verify()
        detached(codes,(len(codes),8))
        j=torch.cdist(codes[:,:4]/self.old.scale,self.old.original/self.old.scale).argmin(-1)
        d=((codes[:,None,4:]-self.pair[j,:,4:])/self.scale).norm(dim=-1)
        k=d.masked_fill(~self.valid[j],torch.inf).argmin(-1)
        return j,k


def refine(old,records,codes,min_parents=2):
    allow_fit(records,'A_fit')
    detached(codes,(len(records),8))
    old.check(records,codes[:,:4])
    check(min_parents>=2,'Inadequate replication')
    n=len(old.indices)
    extra=codes[:,4:]
    scale=extra.std(0,unbiased=False).clamp_min(.01)
    valid=torch.zeros((n,2),dtype=torch.bool,device=codes.device)
    valid[:,0]=True
    examples=codes[old.indices][:,None].expand(n,2,8).clone()
    for j in range(n):
        rows=torch.where(old.cells==j)[0]
        x=extra[rows]/scale
        if torch.unique(x,dim=0).size(0)<2:
            continue
        idx,assigned=medoids(x,2)
        if all(parents(records,rows[assigned==k])>=min_parents for k in (0,1)):
            examples[j]=codes[rows[idx]]
            valid[j,1]=True
    return Dictionary(old,examples,scale,valid,
                      signature(examples,scale,valid,old.original,old.scale))


def coarse_only(old,records,stored):
    """A K=0 dictionary has one atom per cell and no downstream reader."""
    allow_fit(records,'A_fit')
    old.check(records,stored)
    reps=old.original[:,None].clone()
    valid=torch.ones(reps.shape[:2],dtype=torch.bool,device=stored.device)
    scale=old.scale.clone()
    return Dictionary(old,reps,scale,valid,
                      signature(reps,scale,valid,old.original,old.scale))


def read_again(export,expected,records,hand,eligible,old):
    """Exported reader only. No placement module, V, Q or old reward on this path."""
    check(type(export) is HandExport and fingerprint(export)==expected,'Reader identity')
    verify_split(records)
    code,ledger=relabel(export,records,hand,eligible,old,expected)
    return code,dict(reader=expected,records=ledger)


def separate(dictionary,fit,challenge):
    """No siblings across dictionary, predictor fit or A challenge."""
    allow_fit(dictionary,'A_fit')
    allow_fit(fit,'A_fit')
    check(challenge and all(r.role in ('A_valid','A_access') for r in challenge),'Wrong challenge')
    verify_split([*dictionary,*fit,*challenge])
    check(not {r.parent for r in dictionary}.intersection(r.parent for r in fit),'Dictionary sibling')
