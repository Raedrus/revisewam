"""Matched demo-only and learner-state PLACE refits. No live motion or seat supervision."""
from collections import Counter
import time
import sys
import cv2
import numpy as np
import torch
from training.revision_v2.features import dino
from training.revision_v2.replay import unpack
from training.revision_v21.journal import consumed
from . import release_fit as fit,release_rollin as roll,release_replay as replay,release_queries
from .contracts import ROOT,HERE,OUT,DESIGN,check,verify,digest,load,publish,publish_once,hashes

PLAN=ROOT/'plans/revision-v22-placement-corrections.json'
AUTH=roll.REPORT/'correction-authority.json'
EVIDENCE=roll.REPORT/'correction-support.json'
FROZEN=roll.REPORT/'correction-fit.json'
TARGET=OUT/'release-refit'


def register():
    cfg=load(PLAN)
    check(cfg['role']=='actor_rollin_fit' and cfg['design']==digest(DESIGN) and
          cfg['seeds']==[21341,21342,21343] and cfg['arms']==['extra_demo','corrected'] and
          not any(cfg[k] for k in ('promotion','live','confirmation','external')) and
          not TARGET.exists() and not roll.STORE.exists(),'Ineligible or late registration')
    roll.jobs()
    files=[PLAN,DESIGN,replay.LOCK,roll.AUTH,roll.SCHEDULE,roll.FIT,fit.LOCK,roll.CONTEXT,
           HERE/'release_refit.py',HERE/'release_queries.py',HERE/'release_data.py',
           HERE/'tests/test_release_queries.py',HERE/'clearance_teacher.py',HERE/'release_fit.py']
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),role=cfg['role'],live=False))


def read(row,arm):
    f=roll.STORE/row['slot']
    book=roll.ledger.authorize(roll.CYCLE,(roll.ledger.authorize(roll.signed.CYCLE),))
    check(digest(f/'seal.json')==book.sources[f.name].payload and load(replay.RESULT)['head']==book.head,
          'Not the signed practice cohort')
    check(row['role']=='actor_rollin_fit' and consumed(f,row,digest(roll.AUTH)),'Ineligible source')
    m=unpack(f/'motion.npz')
    indices=np.flatnonzero(m['stage']==2)
    if not len(indices):return None
    gate=load(f/'admission.json')
    check(gate['decision']['admit'] is True and gate['tick']==indices[0] and
          np.all(np.diff(indices)==1),'Invalid practice prefix')
    q=m['q'][indices[0]:indices[-1]+2]
    return release_queries.queries(q,m['targets'][indices],gate['measurement']['parameters'],arm)


def signature(y):
    if y is None:return None
    return {k:digest(np.ascontiguousarray(v).tobytes()) for k,v in y.items()}


def audit():
    verify(ROOT,load(AUTH)['sources'])
    verify(ROOT,load(replay.LOCK)['sources'])
    upstream=load(replay.RESULT)
    check(upstream['authority']==digest(replay.LOCK) and upstream['assigned']==42 and
          len(upstream['records'])==42,'No complete motor verification')
    known={r['slot']:r for r in upstream['records']}
    counts=Counter()
    entries=[]
    groups=set()
    arm=load(roll.CONTEXT)['context']['arm']
    for row in roll.jobs():
        f=roll.STORE/row['slot']
        check(digest(f/'seal.json')==known[f.name]['seal'],'Changed practice record')
        ans=read(row,arm)
        item=dict(slot=f.name,seal=known[f.name]['seal'],labels=signature(ans))
        if ans is not None:
            item.update(phase={str(int(k)):int(v) for k,v in Counter(ans['phase']).items()},
                        targets=int(ans['mask'].sum()),post=int((ans['mask'][:,0]&
                        (ans['opened']>0)).sum()),n=len(ans['mask']))
            check(item['n']==known[f.name]['place'],'Missing learner decisions')
            counts['actions']+=item['targets']
            counts['withdrawal']+=item['post']
            counts['post_examples']+=int(item['post']>0)
            if item['targets']:
                counts['prefixes']+=1
                groups.add(row['group'])
        entries.append(item)
    ok=len(groups)>=2 and counts['prefixes']>=12 and counts['post_examples']>=8
    publish(EVIDENCE,dict(records=entries,counts=dict(counts),groups=len(groups),eligible=ok,
                          replay=digest(replay.RESULT),authority=digest(AUTH),external=False))
    print('Correction availability',counts,ok,flush=True)


def refit():
    verify(ROOT,load(AUTH)['sources'])
    evidence=load(EVIDENCE)
    check(evidence['authority']==digest(AUTH) and evidence['replay']==digest(replay.RESULT)
          and evidence['eligible'],'No correction authority')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cfg=load(PLAN)
    records,context=fit.data.sources()
    net=dino()
    demos=fit.data.prepare(fit.data.demonstrations(records,context['model'],net))
    qs=[]
    for row,entry in zip(roll.jobs(),evidence['records'],strict=True):
        f=roll.STORE/row['slot']
        check(f.name==entry['slot'] and digest(f/'seal.json')==entry['seal'],'Changed learner state')
        y=read(row,context['arm'])
        check(signature(y)==entry['labels'],'Different query')
        if y is None:continue
        e=fit.data.sensors(f,net,context['model'])
        check(np.array_equal(e['opened'],y['opened']),'Opening memory mismatch')
        e.update(y)
        qs.append(e)
    queries=fit.data.prepare(qs)
    source,files,_=roll.components()
    verify(source,files)
    output={}
    for arm in cfg['arms']:
        models=[]
        weights={}
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            name='P1-'+str(seed)+'/place.pt'
            model=fit.ReleaseActor()
            model.load_state_dict(torch.load(source/name,map_location='cpu',weights_only=True))
            model.cuda()
            path=TARGET/arm/name
            value=dict(authority=digest(AUTH),inputs=digest(EVIDENCE),seed=seed,arm=arm)
            start=path.parent/'started.json'
            if not start.exists():
                publish(start,value)
                blob=fit.fit_one(model,demos,cfg,seed,queries if arm=='corrected' else demos)
                publish(path,blob)
                publish(path.parent/'done.json',dict(value,checkpoint=digest(path)))
            check(load(start)==value and load(path.parent/'done.json')==dict(value,checkpoint=digest(path)),
                  'Missing trained member')
            model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True))
            models.append(model.eval().requires_grad_(False))
            weights[name]=digest(path)
        publish_once(TARGET/arm/'bundle.json',weights)
        output[arm]=dict(weights=weights,teacher_forced=fit.report(models,demos),
                         correction_diagnostic=fit.report(models,queries))
        print(arm,output[arm]['teacher_forced'],flush=True)
    ok=all(r['teacher_forced']['passed'] for r in output.values())
    publish(FROZEN,dict(authority=digest(AUTH),inputs=digest(EVIDENCE),summary=output,
                        prerequisites=ok,live=False,promotion=False,actor_qualified=False))


if __name__=='__main__':
    {'register':register,'audit':audit,'refit':refit}[sys.argv[1]]()
