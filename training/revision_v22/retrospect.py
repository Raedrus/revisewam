"""Timing challenge for the restricted A-side update. No access to the outcome scorer."""
from dataclasses import dataclass
import numpy as np
import torch
from training.revision_v21.pools import allow_fit,verify_split,PickupPrefix,detached
from training.revision_v21.relabel import fingerprint
from training.revision_v21.access import a_gain,contrast
from .contracts import check,digest,serial
from .archive import signature,refine
from .forecast import (RestrictedPrior,SceneResidual,crossfit,train_prior,balanced,subset,
                       observed_nll)
from .revision import distribution


def identity(records):
    return digest(serial([(r.slot,r.parent,r.source,r.role,r.started,r.finished) for r in records]))


def command_keys(prefix):
    return tuple(tuple(v) for v in prefix.command().cpu().tolist())


def permute(records,prefix):
    """A within-command falsifier with no self or sibling targets."""
    labels=command_keys(prefix)
    dest=[None]*len(records)
    for cmd in sorted(set(labels)):
        group=sorted((i for i,k in enumerate(labels) if k==cmd),key=lambda i:records[i].parent)
        for offset in range(1,len(group)):
            trial=group[offset:]+group[:offset]
            if all(records[i].parent!=records[j].parent for i,j in zip(group,trial,strict=True)):
                for i,j in zip(group,trial,strict=True):
                    dest[i]=j
                break
    check(None not in dest and sorted(dest)==list(range(len(records))),'Cannot shuffle without siblings')
    return dest


def train_residual(model,prefix,records,prior,targets,steps,lr):
    allow_fit(records,'A_fit')
    check(type(model) is SceneResidual and lr>0 and type(steps) is int and steps>0
          and len(prefix.pickup_key)==len(records)==len(prior),'Invalid tilt fit')
    check(torch.equal(model(prefix,prior),prior),'Initial forecast must be unchanged')
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        nll=observed_nll(model(prefix,prior),*targets)
        loss=balanced(nll,records)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return model.eval().requires_grad_(False)


@dataclass(frozen=True,slots=True)
class AccessLock:
    cohort:str
    bundle:str
    issued:int
    point:str
    commands:tuple
    supported:torch.Tensor
    coarse:torch.Tensor
    prior:torch.Tensor
    revised:torch.Tensor
    checksum:str

    def verify(self):
        check(self.checksum==digest(serial([self.cohort,self.bundle,self.issued,self.point,self.commands,
              signature(self.supported,self.coarse,self.prior,self.revised)])),'Changed forecast after lock')


@dataclass(frozen=True,slots=True)
class Update:
    dictionary:object
    records:tuple
    prior:RestrictedPrior
    residual:SceneResidual
    folds:dict
    training_targets:torch.Tensor
    point:str
    variant:str
    key:str

    def identity(self):
        self.dictionary.verify()
        return digest(serial([self.dictionary.seal,identity(self.records),fingerprint(self.prior),
                fingerprint(self.residual),self.folds,signature(self.training_targets),self.point,self.variant]))

    @torch.no_grad()
    def predict(self,records,prefix,coarse,support,issued):
        check(type(prefix) is PickupPrefix and self.key==self.identity() and records and
              all(r.role==records[0].role and r.role in ('A_valid','A_access') for r in records),
              'Only disjoint access panels')
        verify_split([*self.records,*records])
        check(type(issued) is int and issued>max(r.finished for r in self.records) and
              support.dtype==torch.bool and support.shape==(len(records),) and
              len(prefix.pickup_key)==len(records),'Access chronology or support')
        detached(coarse,(len(records),len(self.dictionary.valid)))
        distribution(coarse)
        before=self.prior(prefix)
        after=self.residual(prefix,before)
        # Unsupported observations do not acquire new mass or a new prediction.
        after=torch.where(support[:,None,None],after,before)
        args=(identity(records),self.key,issued,self.point,command_keys(prefix))
        copies=(support.clone(),coarse.clone(),before.clone(),after.clone())
        key=digest(serial([*args,signature(*copies)]))
        return AccessLock(*args,*copies,key)

    @torch.no_grad()
    def assess(self,lock,records,realized,revealed):
        lock.verify()
        check(lock.cohort==identity(records) and lock.bundle==self.key==self.identity() and
              lock.issued<revealed and realized.shape==(len(records),8) and not realized.requires_grad,
              'Access lock or target mismatch')
        seen=torch.isfinite(realized).all(-1)
        check((seen|realized.isnan().all(-1)).all(),'Partially missing target')
        held=lock.supported&seen
        parents=[r.parent for r in records]
        rows=torch.where(held)[0]
        result=dict(assigned=len(records),measured=int(seen.sum()),supported=int(lock.supported.sum()),
                    evaluated=len(rows),point=self.point,variant=self.variant,lock=lock.checksum)
        if not held.any():return dict(result,conditional=None,continuous=None)
        j,k=self.dictionary.targets(realized[held])
        delta=observed_nll(lock.prior[held],j,k)-observed_nll(lock.revised[held],j,k)
        selected=np.array(parents)[held.cpu().numpy()]
        per_command={}
        for u in sorted(set(lock.commands)):
            pick=[i for i,r in enumerate(rows.tolist()) if lock.commands[r]==u]
            if pick:per_command[str(u)]=contrast(delta[pick].cpu(),selected[pick])
        def point(r):
            # Only predictions enter integration. Realized j,k stay in the scoring branch.
            return torch.einsum('nj,njk,jkd->nd',lock.coarse,r,self.dictionary.pair[:,:,4:]).cpu().numpy()
        y=realized[:,4:].clone()
        y[~held]=torch.nan
        extra=a_gain(y.cpu().numpy(),point(lock.prior),point(lock.revised),
                     self.training_targets.cpu().numpy(),parents,lock.commands)
        def categorical(r):
            p=r[rows,j]
            return (p-torch.nn.functional.one_hot(k,num_classes=p.shape[-1])).square().sum(-1)
        return dict(result,conditional=contrast(delta.cpu(),selected),by_command=per_command,
                    brier=contrast((categorical(lock.prior)-categorical(lock.revised)).cpu(),selected),
                    continuous=extra)


def fit(basis,dictionary_records,dictionary_codes,records,prefix,codes,*,point,steps,lr,folds,
        variant='scene'):
    """Only rows with an observed future hold. The enclosing archive keeps all failed starts."""
    check(point in ('reset','lift','carry') and variant in ('scene','restricted','shuffled'),
          'Unregistered access experiment')
    allow_fit(records,'A_fit')
    verify_split([*dictionary_records,*records])
    check(not {r.parent for r in dictionary_records}.intersection(r.parent for r in records),
          'Dictionary overlap')
    book=refine(basis,dictionary_records,dictionary_codes)
    targets=book.targets(codes)
    check(len(prefix.pickup_key)==len(codes)==len(records),'Lost A targets')
    if variant=='shuffled':
        # Preserve U and intent. Break only the association of extra scene history to outcomes.
        order=permute(records,prefix)
        moved=subset(prefix,order)
        prefix=PickupPrefix(moved.pickup_key,torch.cat((moved.localized_intent[:,:4],
                    prefix.localized_intent[:,4:]),1),prefix.destination,prefix.grip_prior,
                    moved.lift_summary,moved.carry_summary)
    oof,assignments=crossfit(prefix,records,targets,book.valid,steps,lr,folds)
    prior=RestrictedPrior(book.valid).to(codes.device)
    train_prior(prior,prefix,records,targets,steps,lr)
    effect=SceneResidual(book.valid.shape,restricted=variant=='restricted').to(codes.device)
    train_residual(effect,prefix,records,oof,targets,steps,lr)
    args=(book,tuple([*dictionary_records,*records]),prior,effect,assignments,
          codes[:,4:].detach().clone(),point,variant)
    return Update(*args,Update(*args,'').identity())
