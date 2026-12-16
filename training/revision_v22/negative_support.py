"""Test additional negative supervision with whole-parent folds and uncensored denominators."""
import sys
import time
import numpy as np
import torch
from training.revision_v2.replay import unpack
from . import approach_practice as practice,command_reference as command,onset_observer as observer
from .contracts import ROOT,HERE,DESIGN,check,verify,hashes,digest,load,publish,OUT

PLAN=ROOT/'plans/revision-v22-negative-support.json'
AUTH=observer.REPORT/'support-authority.json'
LOCK=observer.REPORT/'support-eligibility.json'
RESULT=observer.REPORT/'support-result.json'
STORE=OUT/'negative-support'


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and cfg['arms']==['current','positive','complete'] and
          not any(cfg[k] for k in ('external','live','promotion','confirmation')) and
          not any(p.exists() for p in (practice.ledger.locked(practice.CYCLE),practice.RESULT,STORE,RESULT,LOCK)),
          'Late registration')
    practice.jobs()
    files=[PLAN,DESIGN,practice.PLAN,practice.AUTH,practice.SCHEDULE,command.PLAN,command.AUTH,command.RESULT,
           observer.PLAN,observer.RESULT,HERE/'negative_support.py',HERE/'tests/test_negative_support.py',
           HERE/'approach_practice.py',HERE/'command_reference.py',HERE/'onset_observer.py']
    publish(AUTH,dict(sources=hashes(files),created=time.time_ns(),live=False,external=False,confirmation=False,
                    writable=load(observer.AUTH)['writable'],promotion=False))


def sources():
    verify(ROOT,load(AUTH)['sources'])
    rows=practice.jobs()
    book=practice.ledger.authorize(practice.CYCLE,practice.previous())
    proof=load(practice.RESULT)
    result=practice.summary(rows,proof['records'])
    check(result==proof['summary'] and proof['authority']==digest(practice.AUTH) and
          proof['head']==book.head and proof['signed']==digest(practice.ledger.locked(practice.CYCLE)) and
          proof['role']=='demo_fit' and not proof['external'],'Missing verification')
    check(all(book.slots[r['slot']].role=='demo_fit' and book.slots[r['slot']].parent==r['group'] and
              book.sources[r['slot']].payload==r['seal'] for r in proof['records']),'Not an eligible prefix')
    return proof


def support():
    proof=sources()
    publish(LOCK,dict(authority=digest(AUTH),proof=digest(practice.RESULT),eligible=proof['summary']['sufficient'],
            summary=proof['summary'],live=False,promotion=False,external=False,confirmation=False))
    print(proof['summary'])


def cohort(model):
    proof=sources()
    lock=load(LOCK)
    check(lock['eligible'] and lock['proof']==digest(practice.RESULT) and lock['authority']==digest(AUTH) and
          lock['summary']==proof['summary'] and proof['summary']['sufficient'],'Insufficient coverage')
    demos=[]
    omitted=[]
    for r in proof['records']:
        key=r['slot']
        if r['status'] not in ('instruction_requested','instruction_horizon'):
            omitted.append(key)
            continue
        f=practice.STORE/key
        check(digest(f/'seal.json')==r['seal'],'Different demonstration')
        seal=load(f/'seal.json')
        verify(f,{k:seal[k] for k in ('admission.json','motion.npz')})
        motion=unpack(f/'motion.npz')
        ids=np.flatnonzero(motion['stage']==2)
        check(len(ids)==r['count'] and np.all(np.diff(ids)==1),'Prefix order')
        target=np.flatnonzero(motion['targets'][ids,7:].sum(1)>=.045)
        end=len(ids)-1 if r['status']=='instruction_requested' else None
        check((end is None and not len(target) and len(ids)==150) or
              (end is not None and target.tolist()==[end]),'Unsupported event')
        demos.append((key,r['group'],command.observed(f,ids,motion,model),end))
    return demos,omitted


def partitions(episodes,held,positive):
    groups={}
    for i,(_,group,_,event) in enumerate(episodes):
        if group!=held and (not positive or event is not None):groups.setdefault(group,[]).append(i)
    check(held in {v[1] for v in episodes} and 2<=len(groups)<=3,'Missing parents')
    return [v for _,v in sorted(groups.items())]


def fit(net,arrays,groups,seed,cfg):
    x,y,mask,_=arrays
    p=list(net.parameters())
    check({k.split('.')[0] for k,_ in net.named_parameters()}==set(load(AUTH)['writable']),
          'Unexpected trainable module')
    opt=torch.optim.AdamW(p,lr=cfg['lr'],weight_decay=cfg['decay'],fused=True)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['floor'])
    rng=torch.Generator(device=x.device).manual_seed(seed)
    weights=[]
    for pool in groups:
        w=x.new_zeros(len(x))
        for ids in pool:w[ids]=1./(len(pool)*len(ids))
        check(torch.isclose(w.sum(),w.new_tensor(1.)),'Unnormalized parent weights')
        weights.append(w)
    for _ in range(cfg['steps']):
        ids=torch.cat([torch.multinomial(w,9,replacement=True,generator=rng) for w in weights])
        opt.zero_grad(set_to_none=True)
        loss=observer.nll(net(x[ids]),y[ids],mask[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(p,1.,error_if_nonfinite=True)
        opt.step()
        schedule.step()


def screen(errors,timing,demo,learner,transfer):
    a,b=demo['complete'],demo['positive']
    positive=a['exact']+a['early']+a['missed']
    negative=a['spurious']+a['quiet']
    composable=command.screen(errors,timing,transfer['measured'],transfer['complete'])
    enough=bool(positive and negative and a['spurious']<=.1*negative and 2*a['exact']>=positive)
    specific=bool(a['spurious']<b['spurious'] and learner['complete']['spurious']<=learner['positive']['spurious'])
    return dict(learner_height_transfer=composable,demonstrations=enough,specific=specific,
                representation_study=composable and enough and specific)


def describe(learned,demonstrated,former):
    names=load(PLAN)['arms']
    stats=lambda rows:{k:command.stats(rows,k) for k in names}
    a,b=stats(learned),stats(demonstrated)
    transfer=dict(stats(former),measured=load(command.RESULT)['transfer']['measured'])
    timing=observer.summarize([dict(r,history=r['complete']) for r in learned])
    decision=screen(load(command.RESULT)['errors'],timing,b,a,transfer)
    return dict(learner=a,demo=b,transfer=transfer,timing=timing,decision=decision)


def evaluate(write=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    base,model,errors=command.reference()
    check(model==load(command.RESULT)['reference'] and errors==load(command.RESULT)['errors'],'Changed frame')
    demo,absent=cohort(model)
    learners,omitted=command.assisted(model)
    _,former,missing=command.previous(base,model)
    parents=[sorted({e[1] for e in pool}) for pool in (learners,demo,former)]
    check(list(map(len,parents))==[4,4,7] and len(set().union(*parents))==15,'Parent overlap')
    data=learners+demo
    def row(e):
        return dict(key=e[0],group=e[1],n=len(e[2]),onset=e[3],inputs=digest(e[2].tobytes()))
    table=list(map(row,data))
    old=list(map(row,former))
    cfg=load(observer.PLAN)
    checkpoints={}
    for arm in load(PLAN)['arms']:
        arrays=observer.batch(data,cfg['history'],arm=='current')
        oldx=observer.batch(former,cfg['history'],arm=='current')[0]
        transfer=[]
        for fold,(a,b) in enumerate(zip(*parents[:2],strict=True)):
            idx=torch.cat([arrays[-1][a],arrays[-1][b]])
            one=partitions(learners,a,False)
            two=partitions(demo,b,arm=='positive')
            groups=[one,[[i+len(learners) for i in indices] for indices in two]]
            train={i for family in groups for bucket in family for i in bucket}
            check(train.isdisjoint(idx.tolist()),'Evaluation example in fit')
            forecasts=[]
            for seed in cfg['seeds']:
                torch.manual_seed(seed)
                net=observer.Observer().cuda()
                dest=STORE/arm/f'{fold}-{seed}.pt'
                if write and not dest.exists():
                    fit(net,arrays,groups,seed,cfg)
                    publish(dest,observer.j.save_tensor({k:v.cpu() for k,v in net.state_dict().items()}))
                checkpoints[str(dest.relative_to(STORE))]=digest(dest)
                net.load_state_dict(torch.load(dest,weights_only=True,map_location='cuda'))
                with torch.inference_mode():
                    forecasts.append(net.eval()(arrays[0][idx]).sigmoid().cpu())
                    transfer.append(net(oldx).sigmoid().cpu())
            scores=torch.stack(forecasts).mean(0)
            for i,sample in enumerate(idx.tolist()):
                r=table[sample]
                check(arm not in r and r['group'] in (a,b),'Invalid held-out record')
                r[arm]=observer.outcome(scores[i,:r['n']].numpy(),r['onset'])
            print(arm,fold,flush=True)
        scores=torch.stack(transfer).mean(0)
        for i,r in enumerate(old):r[arm]=observer.outcome(scores[i,:r['n']].numpy(),r['onset'])
    a,b=table[:len(learners)],table[len(learners):]
    return dict(summary=describe(a,b,old),learner=a,demo=b,earlier=old,omitted=omitted,absent=absent,
               missing=missing,authority=digest(AUTH),eligibility=digest(LOCK),checkpoints=checkpoints,
               promotion=False,live=False,actor_update=False,confirmation=False,external=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='support':support()
    elif sys.argv[1]=='fit':
        check(not RESULT.exists(),'Completed')
        data=evaluate(True)
        publish(RESULT,data)
        print(data['summary']['decision'])
    elif sys.argv[1]=='verify':check(evaluate()==load(RESULT),'Mismatch')
    else:raise ValueError('Unknown command')


if __name__=='__main__':main()
