"""Sequential, role-specific learning. Only the hand reader can move from old B to A."""
from collections import Counter
from dataclasses import fields
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v21.pools import Lineage,Hand,allow_fit,verify_split
from training.revision_v21.relabel import fingerprint
from training.revision_v22.archive import seal_coarse,coarse_only
from training.revision_v22.forecast import subset,train_prior,crossfit,balanced,observed_nll
from .common import check,PANEL
from . import models as M

DEV='cuda'


def line(meta):
    return Lineage(**{f.name:meta[f.name] for f in fields(Lineage)})


def stack(items,device=DEV):
    return tuple(torch.stack(x).to(device) for x in zip(*items,strict=True))


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def adam(net,rate):
    params=[w for w in net.parameters() if w.requires_grad]
    check(params and len({id(w) for w in params})==len(params),'Invalid optimizer scope')
    return torch.optim.AdamW(params,lr=rate,weight_decay=.01)


def update(opt,loss):
    opt.zero_grad(set_to_none=True)
    check(torch.isfinite(loss).item(),'Diverged')
    loss.backward()
    nn.utils.clip_grad_norm_([w for g in opt.param_groups for w in g['params']],1.,error_if_nonfinite=True)
    opt.step()


def owner_weights(rows,device=DEV):
    counts=Counter(x['parent'] for x in rows)
    return torch.tensor([1./counts[x['parent']]/len(counts) for x in rows],device=device)


def masked(logits,target,weights):
    valid=target.isfinite()
    w=weights*valid
    return (F.binary_cross_entropy_with_logits(logits,target.nan_to_num(),reduction='none')*w).sum()/w.sum().clamp_min(1.e-9)


def prep_B(rows):
    valid=[(r,x) for r,x in rows if x['admitted']]
    check(valid and all(set(x)=={'admitted','hand','fixture','target','effect'} for _,x in valid),
          'Unexpected placement evidence')
    data=[x for _,x in valid]
    hand=Hand(*stack([x['hand'] for x in data])).triple()
    fixture=stack([x['fixture'] for x in data])
    y=torch.stack([x['target'] for x in data]).to(DEV)
    effect=torch.stack([x['effect'] for x in data]).to(DEV)
    check(y.shape==(len(data),2) and effect.shape==(len(data),64),'Unapproved labels')
    return (hand,fixture,y,effect,owner_weights([r for r,x in valid]))


def fit_B(rows,seed,params,kind):
    allow_fit([line(r) for r,x in rows],'B_old_fit')
    seed_all(seed)
    hand,images,y,effect,mass=prep_B(rows)
    net=M.Response(kind).to(DEV)
    net.initialize(hand,images,y)
    check(bool(net.estimated[0]),'Opening contrast unidentified')
    opt=adam(net,params['rate'])
    logs=[]
    for epoch in range(params['steps']):
        logits,pred,c=net(hand,images)
        o=masked(logits[:,0],y[:,0],mass)
        w=masked(logits[:,1],y[:,1],mass)
        motion=((pred-effect).square().mean(1)*mass).sum()
        spread=F.relu(.2-c.std(0,unbiased=False)).mean()
        loss=o+w+.1*motion+.02*spread+.0005*logits.square().mean()
        update(opt,loss)
        if epoch in (0,params['steps']-1):logs.append([float(v.detach()) for v in (loss,o,w,motion)])
    M.seal(net)
    info=dict(attempts=len(rows),admitted=len(y),known=y.isfinite().sum(0).tolist(),
          positives=(y==1).sum(0).tolist(),estimated=net.estimated.tolist(),
          trace=logs,trained=fingerprint(net),seat=False)
    return net,info


@torch.no_grad()
def B_metrics(net,rows):
    check(all(r['role']=='B_old_valid' for r,x in rows),'Hold-out required')
    hand,images,y,effect,mass=prep_B(rows)
    z,t,c=net(hand,images)
    output={}
    for i,key in enumerate(('open','withdraw')):
        a=y[:,i]
        valid=a.isfinite()
        p=z[:,i].sigmoid()
        output[key]=dict(n=int(valid.sum()),positive=int((a==1).sum()),
            correct=int(((p[valid]>=.5)==a[valid].bool()).sum()),
            brier=float((p[valid]-a[valid]).square().mean()) if valid.any() else None)
    return dict(attempts=len(rows),admitted=len(y),**output)


def choose_dictionary(records,codes,allowed):
    for n in allowed:
        try:coarse=seal_coarse(records,codes,groups=n,min_parents=2)
        except ValueError as e:
            if str(e) not in ('Insufficient coarse coverage','Sparse dictionary'):raise
        else:
            d=coarse_only(coarse,records,codes)
            d.verify()
            return d
    raise ValueError('No supported two-parent hand dictionary')


def A_batch(rows,seed):
    return M.gather([subset(M.prefix(x['menu'],seed),[x['chosen']]) for r,x in rows])


class ReaderOnly(nn.Module):
    """Exactly the trained hand reader and its hand normalization, with no response or V."""
    def __init__(self,source):
        super().__init__()
        from copy import deepcopy
        check(source.kind=='both' and not source.training,'Missing trained reader')
        self.reader=deepcopy(source.core.reader).cpu()
        self.register_buffer('mean_patch',source.mean_patch.detach().cpu().clone())
        M.seal(self)

    @torch.no_grad()
    def forward(self,hand):
        x,f,p=hand
        return self.reader(x,f,p-self.mean_patch)


def fit_A(reader,archive,rows,seed,index,params):
    check(type(reader) is ReaderOnly and not any(p.requires_grad for p in reader.parameters()),'Cross-pool leak')
    old,views=archive
    all_lines=[line(r) for r,x in rows]
    allow_fit(old,'A_fit')
    allow_fit(all_lines,'A_fit')
    verify_split([*old,*all_lines])
    check(not {r.parent for r in old}.intersection(r.parent for r in all_lines),'Reuse of dictionary parent')
    seed_all(seed)
    original=reader(stack(views,'cpu'))
    d=choose_dictionary(old,original,params['cells'])
    kept=[(r,x) for r,x in rows if x['survived'] and x['hand'] is not None]
    records=[line(r) for r,x in kept]
    px=A_batch(kept,index)
    actual=reader(stack([x['hand'] for r,x in kept],'cpu'))
    k=len(d.old.original)
    net=M.GraspForecast(k)
    net.centres.copy_(d.old.original)
    net.scale.copy_(d.old.scale)
    cells=net.assign(actual)
    hits=[]
    for i in range(7):
        ys=[x['survived'] for r,x in rows if x['chosen']==i]
        check(len(ys)==4,'Changed survival denominator')
        hits.append(sum(ys))
        net.survival[i]=(sum(ys)+.5)/(len(ys)+1)
    # The coarse probabilities are represented as a single outer group for the restricted prior.
    targets=(torch.zeros_like(cells),cells)
    args=dict(steps=params['prior_steps'],lr=params['prior_rate'])
    prior,assigns=crossfit(px,records,targets,net.prior.valid,**args,folds=4)
    train_prior(net.prior,px,records,targets,**args)
    opt=adam(net.delta,params['rate'])
    for _ in range(params['steps']):
        base=prior[:,0].detach()
        p=net.delta(px,base)
        loss=balanced(observed_nll(p,cells),records)+.05*(p-base).square().mean()
        update(opt,loss)
    lift=reader(stack([x['lift'] for r,x in kept],'cpu'))
    effect=torch.cat([M.summary(x['carry']['predictions'][index],'main') for _,x in kept])
    obs=torch.cat([lift,effect],1)
    opt=adam(net.carry,params['rate'])
    for _ in range(params['steps']):
        err=F.cross_entropy(net.carry(obs),cells,reduction='none')
        update(opt,balanced(err,records))
    M.seal(net)
    info=dict(dictionary=d.seal,parents=len(set(r.parent for r in old)),fit_parents=len(assigns),
              support=torch.bincount(d.old.cells,minlength=k).tolist(),targets=torch.bincount(cells,minlength=k).tolist(),
              survived=hits,attempts=len(rows),folds=assigns,reader=fingerprint(reader),
              trained=fingerprint(net),loss=float(loss.detach()),cells=k)
    return net,info
