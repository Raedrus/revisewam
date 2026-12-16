"""Test first-request prediction separately from following the instructor's previous command."""
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from . import settling_practice as practice,jaw_coordination as j,jaw_projection as projection
from .contracts import ROOT,HERE,DESIGN,check,load,digest,verify,hashes,publish,publish_once

STORE=j.STORE.parent/'timing'
PLAN=ROOT/'plans/revision-v22-timing-study.json'
AUTH=practice.REPORT/'timing-authority.json'
SUPPORT=practice.REPORT/'timing-support.json'
RESULT=practice.REPORT/'timing-result.json'
DESCRIPTOR=STORE/'features.json'


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and len(set(cfg['optimizer_seeds']))==3 and
          cfg['members']==load(j.PLAN)['members'] and cfg['arms']==['ordinary','onset'] and
          not any(cfg[k] for k in ('external','live','promotion','confirmation')) and
          not any(p.exists() for p in (STORE,AUTH,RESULT,SUPPORT,practice.REPLAY,
                      practice.ledger.locked(practice.CYCLE))),'Late or invalid registration')
    practice.jobs()
    files=[PLAN,DESIGN,j.PLAN,j.AUTH,j.DESCRIPTOR,j.RESULT,projection.RESULT,practice.PLAN,
           practice.AUTH,practice.SCHEDULE,HERE/'jaw_coordination.py',HERE/'settling_practice.py',
           HERE/'timing_study.py',HERE/'tests/test_timing_study.py',HERE/'release_queries.py',
           HERE/'release_data.py',HERE/'release_actor.py',HERE/'release_worker.py']
    publish(AUTH,dict(sources=hashes(files),writable=load(j.AUTH)['writable'],created=time.time_ns(),
        parent=load(j.AUTH)['parent'],conditional=True,promotion=False,confirmation=False,external=False,live=False))


def sources():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    rows=practice.jobs()
    book=practice.ledger.authorize(practice.CYCLE,practice.prior())
    value=load(practice.REPLAY)
    check(value['authority']==digest(practice.AUTH) and value['assisted'] and
          value['head']==book.head and not value['external'] and not value['promotion'] and
          practice.summarize(value['records'])==value['summary'],'Incomplete practice replay')
    mapping={v['slot']:v for v in value['records']}
    check(set(mapping)==set(book.sources)=={r['slot'] for r in rows} and
          all(book.slots[k].role=='actor_rollin_fit' and book.sources[k].payload==v['seal']
              for k,v in mapping.items()),'Unsupported parent')
    return rows,mapping,book,value['summary']


def support():
    _,_,book,stats=sources()
    value=dict(authority=digest(AUTH),replay=digest(practice.REPLAY),head=book.head,summary=stats,
               eligible=stats['eligible_for_timing_study'],promotion=False,confirmation=False,external=False)
    publish(SUPPORT,value)
    print(value)


def approved():
    rows,mapping,book,stats=sources()
    proof=load(SUPPORT)
    check(proof['authority']==digest(AUTH) and proof['replay']==digest(practice.REPLAY)
          and proof['head']==book.head and proof['summary']==stats and proof['eligible']
          and stats['eligible_for_timing_study'],'Independent release labels insufficient')
    projection.inputs()
    check(load(AUTH)['parent']==j.run.components()[1],'Wrong initial actor')
    return rows,mapping


def extract():
    rows,mapping=approved()
    check(not DESCRIPTOR.exists(),'Already extracted')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    j.cv2.setNumThreads(1)
    models,frame=j.diagnosis.load_models()
    net=j.dino()
    seq,parents,names=[],[],[]
    for r in rows:
        k=r['slot']
        rec=mapping[k]
        f=practice.STORE/k
        check(digest(f/'seal.json')==rec['seal'],'Different raw archive')
        if not rec['place']:continue
        verify(f,load(f/'seal.json'))
        e=j.data.sensors(f,net,frame)
        y=j.queries(e['q'],e['targets'],load(f/'admission.json')['measurement']['parameters'],'yaw')
        valid=y['mask'][:,0]
        targets=y['chunk'][:,0,7]
        on=np.flatnonzero(valid&(targets>=.0225))
        check(np.array_equal(targets[valid],e['targets'][valid,7]) and
              np.array_equal(y['opened'],e['opened']) and
              (int(on[0]) if len(on) else None)==rec['onset'],'Invalid corrective label')
        if not valid.any():continue
        e.update(y)
        seq.append(e)
        names.append(k)
        parents.append(rec['group'])
    x,groups,slots=j.extract(models,seq,parents,names)
    check(len(groups)==4 and not set(groups).intersection(
        set().union(*(v['groups'] for v in load(j.DESCRIPTOR)['data'].values()))),'Non-independent groups')
    path=STORE/'assisted.pt'
    publish(path,j.save_tensor({k:v.cpu() for k,v in x.items()}))
    publish(DESCRIPTOR,dict(authority=digest(AUTH),support=digest(SUPPORT),sha=digest(path),
            groups=groups,slots=slots,no_valid=sorted(set(mapping)-set(slots)),labels=int(x['valid'].sum())))


def onset_mass(y,valid):
    """Training-only event weights. The previous closed tick must be a valid predecessor."""
    positive=valid&(y>=.0225)
    focal=positive&(positive.long().cumsum(1)==1)
    before=F.pad(focal[:,1:],(0,1))&valid&~positive
    point=(focal|before).float()
    point=torch.where(positive.any(1,keepdim=True),point,valid.float())
    return point/point.sum(1,keepdim=True).clamp_min(1.)


def objective(y,weight,mass,z,cfg,onset):
    base=j.objective(y,weight,None,z,False)
    if not onset:return base
    sign=2.*(y>=.0225).float()-1.
    worst=(sign[...,None]*z).amin(-1)
    return base+cfg['margin_weight']*(mass*F.softplus(cfg['margin']-worst)).sum(1).mean()


def fit(dataset,groups,prior,seed,cfg,onset):
    parameter=torch.nn.Parameter(prior.clone())
    opt=torch.optim.AdamW([parameter],lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=True)
    check([p for g in opt.param_groups for p in g['params']]==[parameter] and parameter.shape==(3,129),
          'Wrong write set')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['floor'])
    rng=torch.Generator(device=prior.device).manual_seed(seed)
    buckets=[[torch.where(x['group']==g)[0] for g in selected] for x,selected in zip(dataset,groups,strict=True)]
    def part(x,parts):
        ids=torch.cat([g[torch.randint(len(g),(cfg['batch_per_group'],),generator=rng,
                                    device=prior.device)] for g in parts])
        return objective(x['truth'][ids],x['weight'][ids],x['mass'][ids],
                         j.logits(x['features'][ids],parameter),cfg,onset)
    for _ in range(cfg['steps']):
        opt.zero_grad(set_to_none=True)
        loss=.5*(part(dataset[0],buckets[0])+part(dataset[1],buckets[1]))
        loss=loss+cfg['proximal']*(parameter-prior).square().sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([parameter],1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
    return parameter.detach()


def timing(x,z):
    full=(j.jaw(z).mean(-1)>=.0225)&x['active']
    reference=(x['truth']>=.0225)&x['valid']
    expected=reference.any(1)
    first=reference.float().argmax(1)
    hit=full.any(1)
    pred=full.float().argmax(1)
    return dict(j.measure(x,z),expected=int(expected.sum()),early=int((expected&hit&(pred<first)).sum()),
        exact=int((expected&hit&(pred==first)).sum()),missed=int((expected&(~hit|(pred>first))).sum()),
        spurious=int((~expected&(full&x['valid']).any(1)).sum()),suppressed=int((expected&~hit).sum()))


def screen(parent,control,candidate,legacy):
    t=candidate['held']
    d=candidate['teacher']
    u=candidate['legacy']
    return bool(t['exact']>parent['exact'] and t['early']<parent['early'] and
        t['spurious']<=parent['spurious'] and t['partial']<parent['partial'] and
        t['exact']>=control['held']['exact'] and t['suppressed']==0 and not t['post_reclose']
        and t['label_errors']<=t['labels']*.01 and j.screen(legacy,u,d)
        and u['requests']==u['n'] and not u['post_reclose'])


def dataset():
    approved()
    desc=load(DESCRIPTOR)
    check(desc['authority']==digest(AUTH) and desc['support']==digest(SUPPORT) and
          digest(STORE/'assisted.pt')==desc['sha'],'Feature drift')
    demo,assisted,legacy=[torch.load(path,weights_only=True,map_location='cuda') for path in
                         (j.STORE/'demo.pt',STORE/'assisted.pt',j.STORE/'practice.pt')]
    for x in (demo,assisted):x['mass']=onset_mass(x['truth'],x['valid'])
    return demo,assisted,legacy


def evaluate(write=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    demo,assisted,legacy=dataset()
    cfg=load(PLAN)
    models,_=j.diagnosis.load_models()
    prior=j.readout(models)
    parent=timing(assisted,j.logits(assisted['features'],prior))
    check(parent['expected']==load(SUPPORT)['summary']['openings'] and
          parent['early']==load(SUPPORT)['summary']['earlier_learner'] and
          parent['exact']==load(SUPPORT)['summary']['simultaneous'],'Batched learner discrepancy')
    prev=j.measure(legacy,j.logits(legacy['features'],prior))
    check(prev==load(j.RESULT)['parent'],'Practice drift')
    parts=sorted(set(assisted['group'].tolist()))
    training=sorted(set(demo['group'].tolist()))
    check(len(parts)==len(training)==4,'Incomplete parents')
    arms={}
    snapshots={}
    for arm in cfg['arms']:
        oof=torch.full_like(j.logits(assisted['features'],prior),float('nan'))
        by_group={}
        for i in [*parts,None]:
            selected=[k for k in parts if k!=i]
            members=[]
            for seed in cfg['optimizer_seeds']:
                dest=STORE/'optimizer'/arm/f'{i}-{seed}.pt'
                if write and not dest.exists():
                    fitted=fit([demo,assisted],[training,selected],prior,seed,cfg,arm=='onset')
                    publish(dest,j.save_tensor(fitted.cpu()))
                members.append(torch.load(dest,weights_only=True,map_location='cuda'))
                snapshots[str(dest.relative_to(STORE))]=digest(dest)
            theta=torch.stack(members).mean(0)
            check(torch.isfinite(theta).all(),'Nonfinite checkpoint')
            if i is None:break
            held=assisted['group']==i
            oof[held]=j.logits(assisted['features'][held],theta)
            by_group[str(i)]=timing({k:v[held] for k,v in assisted.items()},oof[held])
            print(arm,i,by_group[str(i)],flush=True)
        check(torch.isfinite(oof).all(),'Missing fold')
        weights={}
        for index,seed in enumerate(cfg['members']):
            name=f'P1-{seed}/place.pt'
            path=STORE/arm/name
            expected=j.export_state(models[index],theta[index].cpu())
            if write and not path.exists():publish(path,j.save_tensor(expected))
            got=torch.load(path,weights_only=True,map_location='cpu')
            check(got.keys()==expected.keys() and all(torch.equal(got[k],v) for k,v in expected.items()),
                  'Unexpected update')
            weights[name]=digest(path)
        if write:publish_once(STORE/arm/'bundle.json',weights)
        check(load(STORE/arm/'bundle.json')==weights,'Changed export')
        arms[arm]=dict(held=timing(assisted,oof),folds=by_group,weights=weights,
                teacher=j.measure(demo,j.logits(demo['features'],theta)),
                legacy=j.measure(legacy,j.logits(legacy['features'],theta)))
    return dict(parent=parent,previous=prev,arms=arms,authority=digest(AUTH),support=digest(SUPPORT),
            descriptor=digest(DESCRIPTOR),snapshots=snapshots,
            development=screen(parent,arms['ordinary'],arms['onset'],prev),promotion=False,
            live=False,external=False,confirmation=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='support':support()
    elif sys.argv[1]=='extract':extract()
    elif sys.argv[1]=='fit':
        check(not RESULT.exists(),'Already completed')
        value=evaluate(True)
        publish(RESULT,value)
        print(value['development'])
    elif sys.argv[1]=='verify':
        check(evaluate()==load(RESULT),'Timing replay failed')
    else:raise ValueError('Unknown command')


if __name__=='__main__':main()
