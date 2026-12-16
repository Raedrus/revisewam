"""Factorized P1 training. Eligibility here permits only a separate development registration."""
import io
import sys
import time
import numpy as np
import torch
from . import continuation_fit as old,finish_learning as learn,finish_interface as interface
from . import finish_evidence as audit,continuation as practice
from .finish_head import FinishReadout
from .contracts import ROOT,HERE,OUT,DESIGN,load,verify,publish,check,digest,hashes

PLAN=ROOT/'plans/revision-v22-completion-fit.json'
REPORT=ROOT/'reports/revision-v22-completion-20261215'
AUTH=REPORT/'fit-authority.json'
RESULT=REPORT/'fit-result.json'
STORE=OUT/'completion-fit'
MOTOR=STORE/'feedback'
HEAD=STORE/'readout'
ARMS=('original','finish','feedback')


def source():
    return practice.past.s.old.components()


def register():
    cfg=load(PLAN)
    inherited=load(old.PLAN)
    keys=('seeds','steps','lr','floor','weight_decay','per_parent','ticks_per_example','writable')
    check(not AUTH.exists() and not STORE.exists() and cfg['design']==digest(DESIGN)
          and cfg['sources']==['demo_fit','actor_rollin_fit'] and tuple(cfg['actors'])==ARMS
          and all(cfg[k]==inherited[k] for k in keys) and
          not any(cfg[k] for k in ('promotion','live','external','confirmation')),'Invalid training scope')
    pins=[f/'verification.json' for f in (practice.REPORT,audit.REPORT,interface.FOLDER)]
    for p in pins:verify(ROOT,load(p)['artifacts'])
    check(not load(pins[0])['summary']['fit']['passed'] and load(pins[2])['summary']['changed_abort']==0
          and load(pins[1])['summary']['assigned']['censored']==32,'Wrong parent findings')
    book,rows=old.approved()
    demos,_=old.clone.data.sources()
    check(len(demos)==56 and len(rows)==112 and set(book.parents).isdisjoint(r['group'] for r in demos),
          'Cross-role use')
    directory,manifest,_=source()
    verify(directory,manifest)
    check(manifest==load(old.LOCK)['control'] and load(old.CACHE)['head']==book.head,'Wrong parent')
    paths=[*pins,PLAN,DESIGN,old.AUTH,old.LOCK,old.CACHE,old.PLAN,audit.AUDIT,audit.AUTH,
           directory/'bundle.json',practice.AUTH,practice.SCHEDULE,practice.ledger.locked(practice.CYCLE),
           interface.AUTH,interface.RESULT,HERE/'completion_fit.py',HERE/'tests/test_completion_fit.py',
           HERE/'finish_head.py',HERE/'finish_learning.py',HERE/'continuation_learn.py',
           HERE/'coord_data.py',HERE/'coord_fit.py',HERE/'coord_learn.py',HERE/'continuation_fit.py',
           HERE/'continuation_metrics.py',HERE/'release_data.py',HERE/'release_actor.py']
    publish(AUTH,dict(sources=hashes(paths),created=time.time_ns(),parent=manifest,head=book.head,
                       training_only=True,live=False,promotion=False,confirmation=False,external=False))


def authority():
    a=load(AUTH)
    verify(ROOT,a['sources'])
    check(a['training_only'] and a['parent']==source()[1] and a['head']==load(old.CACHE)['head'] and
          not any(a[k] for k in ('live','promotion','confirmation','external')),'Not approved')
    return load(PLAN)


def optimize(net,i,seed,demos,valid,roll,cfg):
    torch.manual_seed(seed)
    model,params=learn.parent.initialize(net,cfg)
    optimizer=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'],fused=params[0].is_cuda)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,cfg['steps'],eta_min=cfg['floor'])
    teacher=learn.parent.samples(demos,seed+11000,cfg)
    updates=learn.parent.samples(roll,seed+22000,cfg)
    for t in range(cfg['steps']):
        optimizer.zero_grad(set_to_none=True)
        loss=.5*(learn.demonstration(model,demos,i,teacher[t],valid)+
                 old.learn.practice_loss(model,roll.x,i,updates[t]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        schedule.step()
    model.requires_grad_(False)
    learn.parent.fixed(model,net)
    return model


def readout(directory=HEAD,device='cuda'):
    weights=load(directory/'bundle.json')
    check(set(weights)=={'finish.pt'},'Unexpected head file')
    verify(directory,weights)
    model=FinishReadout()
    model.load_state_dict(torch.load(directory/'finish.pt',map_location='cpu',weights_only=True))
    return model.eval().to(device)


def build(models,demos,valid,roll,cfg,write):
    identity=digest(AUTH)
    if write:
        check(not STORE.exists(),'Previously attempted fit')
        publish(STORE/'started.json',dict(authority=identity))
        model=learn.train_readout(demos,valid)
        buf=io.BytesIO()
        torch.save(model.state_dict(),buf)
        publish(HEAD/'finish.pt',buf.getvalue())
        publish(HEAD/'bundle.json',{'finish.pt':digest(HEAD/'finish.pt')})
    check(load(STORE/'started.json')==dict(authority=identity),'Unregistered fit')
    head=readout()
    feedback=[]
    files={}
    for i,seed in enumerate(cfg['seeds']):
        path=MOTOR/f'P1-{seed}'/'place.pt'
        control=dict(authority=identity,seed=seed,version='censored_feedback')
        if write:
            publish(path.with_name('started.json'),control)
            net=optimize(models[i],i,seed,demos,valid,roll,cfg)
            old.trained.store(net,MOTOR,seed,control)
        feedback.append(old.trained.member(path,models[i],control))
        files[str(path.relative_to(MOTOR))]=digest(path)
        print('Verified member',seed,flush=True)
    if write:publish(MOTOR/'bundle.json',files)
    check(load(MOTOR/'bundle.json')==files,'Unsealed ensemble')
    return [('original',models,None),('finish',models,head),('feedback',feedback,head)]


@torch.no_grad()
def forecast(models,head,cache):
    x=cache.x
    raw=[learn.data.predict(net,x,i,slice(None)) for i,net in enumerate(models)]
    motion,logits=[torch.stack([v[j] for v in raw]).mean(0) for j in (0,1)]
    combined=logits if head is None else head(x['b'],logits)
    check(torch.isfinite(motion).all().item() and torch.isfinite(combined).all().item() and
          torch.equal(learn.data.decision(combined)==2,learn.data.decision(logits)==2),'Changed abort')
    return motion.cpu().numpy(),combined.cpu().numpy()


def rehearsal(demos,records,a,e):
    x=demos.x
    target=x['chunk'][:,0].cpu().numpy()
    opened=x['opened'].cpu().numpy().astype(bool)
    states=x['b'][:,0,42].cpu().numpy()
    # Undo the parent actor's fixed normalization for reporting only.
    z=states*.07+.08
    jaw=a[:,0,7]>=.0225
    event=2-np.argmax(e[:,0,::-1],axis=1)
    kinds={r['slot']:r['kind'] for r in records}
    obs=[]
    for s in demos.segments:
        sl=slice(s.begin,s.end)
        stop=old.metrics.first(event[sl]!=0)
        i=s.begin+stop if stop is not None else None
        obs.append(dict(slot=s.key,kind=kinds[s.key],request=bool(jaw[sl].any()),
            first_stop=stop,stop_z_mm=None if i is None else float(z[i])*1000,
            valid=bool(i is not None and opened[i] and event[i]==1 and z[i]>=.09)))
    def count(kind):return sum(r['kind']==kind and r['valid'] for r in obs)
    return dict(requests=sum(r['request'] for r in obs),n=len(obs),post=int(opened.sum()),
             reclosed=int((~jaw&opened).sum()),arm_error_mrad=float(abs(a[:,0,:7]-target[:,:7]).mean()*1000),
             observed=sum(v['kind']=='observed' for v in obs),valid=count('observed'),
             censored_valid=count('censored'),records=obs)


def examine(roll,a,e):
    x=roll.x
    records={}
    for s in roll.segments:
        ix=slice(s.begin,s.end)
        phase,opened,z,chunk,j=[x[k][ix].cpu().numpy() for k in ('phase','opened','z','chunk','j')]
        rec=old.metrics.measure(a[ix,0],e[ix,0],phase,opened,z,chunk[:,0],j)
        rec['veto_target']=bool(int(x['events'][s.end-1,0])==2)
        rec['veto_match']=bool(rec['veto_target'] and rec['code']==2 and rec['stop']==rec['n']-1)
        records[s.key]=rec
    return records


def summary(reports,rows):
    check(set(reports)==set(ARMS) and len({r['slot'] for r in rows})==len(rows)==112 and
          sum(r['present'] for r in rows)==94,'Lost source')
    stats={}
    criteria={}
    for arm,v in reports.items():
        check(v['n']==48 and v['observed']==16 and v['post'] and
              all((arm in r)==r['present'] for r in rows),'Invalid coverage')
        arms={c:old.metrics.stats(rows,arm,c) for c in practice.CONDITIONS}
        stats[arm]=arms
        samples=[r[arm] for r in rows if r['present'] and r[arm]['veto_target']]
        check(len(samples)==6 and arms['prompt']['n']==46 and arms['delayed']['n']==42,'Lost exercise')
        stats[arm]['vetoes']=dict(n=len(samples),exact=sum(r['veto_match'] for r in samples))
        if arm=='original':continue
        criteria[arm+'_demonstration']=bool(v['requests']*10>=9*v['n'] and v['arm_error_mrad']<2. and
                  100*v['reclosed']<=v['post'] and v['valid']*10>=9*v['observed'])
        for condition in practice.CONDITIONS:
            k=arms[condition]
            criteria[arm+'_'+condition]=bool(k['requests']*10>=9*k['n'] and k['finish']*10>=9*k['n']
                   and k['premature']==0 and k['post']>0 and 100*k['reclosed']<=k['post'])
    base=stats['original']['delayed']
    candidate=stats['feedback']['delayed']
    criteria['response']=bool(candidate['waiting_error_mm']<base['waiting_error_mm'] and
              sum(candidate['per_parent'][k]<w for k,w in base['per_parent'].items())>=3 and
              candidate['withdraw']*10>=candidate['n']*9)
    return dict(stats=stats,criteria=criteria,eligible_for_parity=all(criteria.values()))


def evaluate(write=False):
    cfg=authority()
    if write:check(not RESULT.exists() and not STORE.exists(),'Closed study')
    inventory=audit.audit()
    check(inventory==load(audit.AUDIT),'Changed supervision')
    models,roll=old.cache()
    demos,_=learn.data.demos(models)
    check({s.parent for s in demos.segments}.isdisjoint(s.parent for s in roll.segments),'Role overlap')
    valid=learn.masks(demos,inventory)
    variants=build(models,demos,valid,roll,cfg,write)
    # Attach physical mask for readout only after models are frozen. No seat grade here.
    table={r['slot']:dict(slot=r['slot'],condition=r['condition'],parent=r['group'],
             present=r['slot'] not in roll.absent,clear=False) for r in load(practice.SCHEDULE)['rows']}
    for s in roll.segments:
        table[s.key]['clear']=int(roll.x['events'][s.end-1,0])==1
    reports={}
    baseline=None
    for name,nets,head in variants:
        reports[name]=rehearsal(demos,inventory['records'],*forecast(nets,head,demos))
        a,e=forecast(nets,head,roll)
        if name=='original':baseline=a
        if name=='finish':check(np.array_equal(a,baseline),'Changed commands in finish-only control')
        for k,v in examine(roll,a,e).items():table[k][name]=v
    rows=list(table.values())
    return dict(authority=digest(AUTH),head=load(HEAD/'bundle.json'),feedback=load(MOTOR/'bundle.json'),
        demo=reports,records=rows,summary=summary(reports,rows),training_source=True,live=False,
        model_parameters_per_member=sum(p.numel() for p in models[0].parameters()),
        updated_parameters_per_member=sum(p.numel() for k,p in models[0].named_parameters() if k in cfg['writable']),
        readout_buffers=sum(x.numel() for x in variants[-1][-1].buffers()),
        external=False,promotion=False,confirmation=False)


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='fit':
        result=evaluate(True)
        publish(RESULT,result)
        print(result['summary']['criteria'])
    elif op=='verify':check(evaluate()==load(RESULT),'Different result')
    else:raise ValueError('Unknown action')


if __name__=='__main__':main()
