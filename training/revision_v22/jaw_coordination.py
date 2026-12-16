"""Restricted, offline P1 readout calibration using only signed motor practice."""
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
import sys
import time
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_v2.features import dino
from training.revision_v2.imitate import mini
from . import release_data as data,opening_analysis as diagnosis,opening_practice as run
from .release_queries import queries
from .contracts import ROOT,HERE,OUT,DESIGN,check,load,digest,verify,hashes,publish,publish_once,serial

PLAN=ROOT/'plans/revision-v22-jaw-coordination.json'
AUTH=run.REPORT/'jaw-authority.json'
RESULT=run.REPORT/'jaw-calibration.json'
STORE=OUT/'stability/jaws'
DESCRIPTOR=STORE/'features.json'


def authorize():
    run.jobs()
    record=load(diagnosis.RESULT)
    book=run.ledger.authorize(run.CYCLE,run.prior())
    check(record['source']==digest(run.REPLAY) and record['head']==book.head
          and record['authority']==digest(diagnosis.AUTH) and record['summary']['coordination_evidence']
          and record['summary']==diagnosis.summary(record['records']),'No coordination evidence')
    allowed={r['slot']:r for r in load(run.REPLAY)['records']}
    check(len(allowed)==56 and set(allowed)==set(book.sources),'Incomplete signed practice')
    return book,allowed


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and not STORE.exists() and not RESULT.exists()
          and not any(cfg[k] for k in ('live','promotion','external','confirmation'))
          and cfg['arms']==['independent','coordinated'] and len(set(cfg['optimizer_seeds']))==3,
          'Wrong scope')
    book,_=authorize()
    old=run.roll.signed
    files=[PLAN,DESIGN,diagnosis.RESULT,diagnosis.AUTH,run.REPLAY,run.AUTH,run.ledger.locked(run.CYCLE),
           old.AUTH,old.RESULT,old.PROBE,run.ledger.locked(old.CYCLE),HERE/'jaw_coordination.py',
           HERE/'tests/test_jaw_coordination.py',HERE/'release_data.py',HERE/'release_actor.py',
           HERE/'release_queries.py',HERE/'clearance_teacher.py',HERE/'opening_analysis.py',
           ROOT/'training/revision_v2/imitate.py',ROOT/'training/revision_v2/control_data.py',
           ROOT/'training/revision_v2/features.py',ROOT/'training/revision_v21/actors.py']
    source,weights,_=run.components()
    verify(source,weights)
    check(sorted(weights)==['P1-%d/place.pt'%n for n in cfg['members']],'Missing member')
    files.extend(source/k for k in weights)
    publish(AUTH,dict(time_ns=time.time_ns(),sources=hashes(files),practice=book.head,parent=weights,
               writable=['motor.weight[7,:]','motor.bias[7]'],trainable_per_member=129,
               live=False,confirmation=False,promotion=False,external=False))


def verify_inputs():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    book,allowed=authorize()
    check(book.head==auth['practice'] and run.components()[1]==auth['parent'],'Fit drift')
    return book,allowed


def readout(models):
    w=torch.stack([torch.cat((m.motor.weight[7],m.motor.bias[7:8])) for m in models])
    check(w.shape==(3,129) and not w.requires_grad,'Expected frozen 3-member readout')
    return w.detach().clone()


def logits(features,theta):
    return 6*((features*theta).sum(-1)-.5625)


def jaw(values):
    return .002+.038*values.sigmoid()


def boundary(y,mask,prior):
    """Post-hoc weights for training, never a release-time feature."""
    keep=torch.zeros_like(mask)
    changed=(y[:,1:]!=y[:,:-1])&mask[:,1:]&mask[:,:-1]
    keep[:,1:]=changed
    around=F.max_pool1d(keep.float()[:,None],9,1,4)[:,0]>0
    width=2000*jaw(prior)
    split=(width.min(-1).values<45)&(width.max(-1).values>=45)
    interior=((width>8)&(width<72)).any(-1)
    valid=(around|split|interior)&mask
    return valid.float()/valid.sum(1,keepdim=True).clamp_min(1)


@torch.no_grad()
def extract(models,episodes,groups,slots):
    check(len(episodes)==len(groups)==len(slots)>0,'No eligible episodes')
    x=data.prepare(episodes)
    b=mini(x,torch.arange(len(episodes),device='cuda'),False)
    observed=[]
    for net in models:
        values=[]
        handle=net.motor.register_forward_pre_hook(lambda m,args:values.append(args[0].detach()))
        try:
            out,_,_=net(b)
        finally:handle.remove()
        check(len(values)==1,'Shared invocation state')
        observed.append(values[0])
    h=torch.stack(observed,2)
    h=torch.cat((h,torch.ones_like(h[...,:1])),-1)
    prior=logits(h,readout(models))
    check(torch.allclose(jaw(prior[...,2]),out[:,:,0,7],atol=2.e-6,rtol=0),'Misindexed readout')
    valid=x['mask'][:,:,0]
    target=x['chunk'][:,:,0,7]
    weight=x['weight'][:,:,0]*valid
    weight=weight/weight.sum(1,keepdim=True).clamp_min(1.e-12)
    end=torch.tensor([len(e['targets']) for e in episodes],device=h.device)
    active=torch.arange(h.shape[1],device=h.device)[None]<end[:,None]
    check(not (valid&~active).any(),'Unknown action included')
    mapping={g:i for i,g in enumerate(sorted(set(groups)))}
    ids=torch.tensor([mapping[g] for g in groups],device=h.device)
    return dict(features=h,truth=target,weight=weight,focus=boundary(target,valid,prior),valid=valid,
                active=active,opened=x['opened'].bool(),group=ids),mapping,slots


def save_tensor(obj):
    f=BytesIO()
    torch.save(obj,f)
    return f.getvalue()


def build():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cv2.setNumThreads(1)
    book,allowed=verify_inputs()
    check(not DESCRIPTOR.exists(),'Already extracted')
    records,context=data.sources()
    check(context['arm']=='yaw','Unknown teacher family')
    models,ref=diagnosis.load_models()
    check(ref==context['model'],'Different optical checkpoint')
    dino_v=dino()
    old=data.demonstrations(records,ref,dino_v)
    demo=[r for r in records if r['count']]
    variables={}
    variables['demo']=extract(models,old,[r['group'] for r in demo],[r['slot'] for r in demo])
    seq=[]
    parents=[]
    slots=[]
    labels={}
    for row in run.jobs():
        k=row['slot']
        f=run.STORE/k
        check(book.sources[k].payload==allowed[k]['seal']==digest(f/'seal.json')
              and book.slots[k].role=='actor_rollin_fit','Different practice')
        if not allowed[k]['place']:continue
        seal=load(f/'seal.json')
        verify(f,{name:seal[name] for name in ('motion.npz','images.npz','arrival-wrist.png','admission.json')})
        e=data.sensors(f,dino_v,ref)
        y=queries(e['q'],e['targets'],load(f/'admission.json')['measurement']['parameters'],'yaw')
        check(np.array_equal(e['opened'],y['opened']),'Noncausal memory')
        labels[k]={key:digest(t.tobytes()) for key,t in y.items()}
        e.update(y)
        seq.append(e)
        parents.append(row['group'])
        slots.append(k)
    variables['practice']=extract(models,seq,parents,slots)
    check(set(variables['practice'][1]).isdisjoint(variables['demo'][1]),'Shared parent')
    meta={}
    for k,(x,groups,names) in variables.items():
        path=STORE/(k+'.pt')
        raw=save_tensor({key:value.cpu() for key,value in x.items()})
        publish(path,raw)
        meta[k]=dict(sha=digest(path),groups=groups,slots=names,
                   motor_labels=int(x['valid'].sum()),focused=int((x['focus']>0).sum()))
        print(k,len(names),meta[k]['motor_labels'],meta[k]['focused'],flush=True)
    publish(DESCRIPTOR,dict(authorization=digest(AUTH),data=meta,queries=labels,
                      unlabelled_practice=sorted(set(allowed)-set(slots)),
                      missing_teacher=sorted(r['slot'] for r in records if not r['count'])))


def objective(y,weight,focus,values,coordinated):
    gap=jaw(values)
    target=y.unsqueeze(-1)
    task=F.smooth_l1_loss((gap-target)/.020,torch.zeros_like(gap),beta=.15,reduction='none')
    task=task+.25*F.binary_cross_entropy_with_logits(values,(target>.0225).expand_as(gap).float(),
                                                      reduction='none')
    loss=(weight*task.mean(-1)).sum(1)
    if coordinated:
        dispersion=((values-values.mean(-1,keepdim=True))/6.).square().mean(-1)
        loss=loss+.5*(focus*dispersion).sum(1)
    return loss.mean()


def fit(dataset,selection,prior,seed,coordinated,cfg):
    theta=torch.nn.Parameter(prior.clone())
    opt=torch.optim.AdamW([theta],lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=True)
    check([p for g in opt.param_groups for p in g['params']]==[theta] and theta.numel()==387,
          'Unexpected optimizer authority')
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['floor'])
    rng=torch.Generator(device=prior.device).manual_seed(seed)
    buckets=[]
    for x,groups in zip(dataset,selection,strict=True):
        buckets.append([torch.where(x['group']==g)[0] for g in groups])
    def part(x,partitions):
        idx=torch.cat([g[torch.randint(len(g),(cfg['batch_per_group'],),generator=rng,device=prior.device)]
                       for g in partitions])
        values=logits(x['features'][idx],theta)
        return objective(x['truth'][idx],x['weight'][idx],x['focus'][idx],values,coordinated)
    for _ in range(cfg['steps']):
        opt.zero_grad(set_to_none=True)
        loss=(part(dataset[0],buckets[0])+part(dataset[1],buckets[1]))*.5
        loss=loss+.05*(theta-prior).square().sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([theta],1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
    return theta.detach()


@torch.no_grad()
def measure(x,values):
    widths=jaw(values)*2000
    gap=widths.mean(-1)
    valid=x['active']
    full=(gap>=45)&valid
    before=full.long().cumsum(1)==0
    partial=valid&before&(gap>=16)&(gap<45)
    split=valid&(widths.min(-1).values<45)&(widths.max(-1).values>=45)
    reopened=valid&x['opened']&~full
    return dict(n=len(gap),requests=int(full.any(1).sum()),partial=int(partial.any(1).sum()),
        split=int(split.any(1).sum()),split_ticks=int(split.sum()),post_reclose=int(reopened.sum()),
        label_errors=int(((full!=(x['truth']>=.0225))&x['valid']).sum()),labels=int(x['valid'].sum()))


def screen(parent,held,demo):
    return bool(held['partial']<parent['partial'] and held['split']<parent['split']
        and held['requests']>=parent['requests']-1 and demo['requests']==demo['n']
        and not demo['post_reclose'] and demo['label_errors']<=.01*demo['labels'])


def export_state(model,theta):
    old=model.state_dict()
    new={k:v.detach().cpu().clone() for k,v in old.items()}
    new['motor.weight'][7].copy_(theta[:128])
    new['motor.bias'][7].copy_(theta[128])
    for key,v in new.items():
        a,b=old[key].cpu(),v
        if key in ('motor.weight','motor.bias'):
            ids=torch.arange(len(a))!=7
            a,b=a[ids],b[ids]
        check(torch.equal(a,b),'Frozen state changed')
    return new


def train():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    verify_inputs()
    cfg=load(PLAN)
    desc=load(DESCRIPTOR)
    check(desc['authorization']==digest(AUTH) and not RESULT.exists(),'Different inputs or completed run')
    demo,practice=dataset=[torch.load(STORE/(k+'.pt'),map_location='cuda',weights_only=True)
              for k in ('demo','practice') if digest(STORE/(k+'.pt'))==desc['data'][k]['sha']]
    models,_=diagnosis.load_models()
    prior=readout(models)
    parent=measure(practice,logits(practice['features'],prior))
    observed=load(diagnosis.RESULT)['summary']['counts']
    check(parent['partial']==observed['partial']['examples'] and parent['requests']==observed['request']['examples'],
          'Historical jaw disagreement')
    groups=sorted(set(practice['group'].tolist()))
    training=sorted(set(demo['group'].tolist()))
    check(len(groups)==len(training)==4,'Missing parent')
    result={}
    snapshots={}
    print('Parent',parent,flush=True)
    for arm in cfg['arms']:
        oof=torch.full_like(logits(practice['features'],prior),float('nan'))
        for idx in [*groups,None]:
            train=[k for k in groups if k!=idx]
            members=[]
            for seed in cfg['optimizer_seeds']:
                path=STORE/'optimizers'/arm/(str(idx)+'-'+str(seed)+'.pt')
                if not path.exists():
                    updated=fit(dataset,[training,train],prior,seed,arm=='coordinated',cfg)
                    publish(path,save_tensor(updated.cpu()))
                snapshots[str(path.relative_to(STORE))]=digest(path)
                members.append(torch.load(path,map_location='cuda',weights_only=True))
            theta=torch.stack(members).mean(0)
            if idx is not None:
                held=practice['group']==idx
                oof[held]=logits(practice['features'][held],theta)
                continue
            files={}
            for i,seed in enumerate(cfg['members']):
                name=f'P1-{seed}/place.pt'
                path=STORE/arm/name
                expected=export_state(models[i],theta[i].cpu())
                if not path.exists():publish(path,save_tensor(expected))
                actual=torch.load(path,map_location='cpu',weights_only=True)
                check(actual.keys()==expected.keys() and all(torch.equal(actual[k],v) for k,v in expected.items()),
                      'Published state drift')
                files[name]=digest(path)
            publish_once(STORE/arm/'bundle.json',files)
        check(torch.isfinite(oof).all().item(),'Incomplete holdout predictions')
        held=measure(practice,oof)
        original=measure(demo,logits(demo['features'],theta))
        result[arm]=dict(held=held,teacher=original,weights=files,passed=screen(parent,held,original))
        print(arm,held,original,result[arm]['passed'],flush=True)
    publish(RESULT,dict(authority=digest(AUTH),descriptor=digest(DESCRIPTOR),snapshots=snapshots,
            parent=parent,arms=result,eligible_for_new_development=result['coordinated']['passed'],
            promotion=False,live=False,external=False,confirmation=False))


if __name__=='__main__':
    {'register':register,'extract':build,'train':train}[sys.argv[1]]()
