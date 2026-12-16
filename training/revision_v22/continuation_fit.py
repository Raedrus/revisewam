"""Immutable M2 continuation experiment. No serving, seating feedback or motion authority."""
import time
import sys
import torch
import numpy as np
from training.revision_v21.executor import LOG
import cv2
from . import continuation as task,continuation_data as dataset,continuation_learn as learn
from . import continuation_metrics as metrics,coord_fit as trained,release_fit as clone
from . import coord_data as data,opening_analysis as base,release_refit
from .contracts import ROOT,HERE,DESIGN,OUT,load,hashes,publish,verify,digest,check

PLAN=ROOT/'plans/revision-v22-continuation-fit.json'
AUTH=task.REPORT/'fit-protocol.json'
LOCK=task.REPORT/'fit-authority.json'
CACHE=task.REPORT/'frozen-features.json'
RESULT=task.REPORT/'fit-results.json'
STORE=OUT/'continuation-fit'
FEATURES=STORE/'features'
MODELS=STORE/'folds'


def register():
    cfg=load(PLAN)
    check(not any(path.exists() for path in (task.BLIND,task.RESULT,AUTH,LOCK,STORE,CACHE,RESULT))
          and cfg['design']==digest(DESIGN) and cfg['role']=='actor_rollin_fit' and cfg['teacher']=='demo_fit'
          and cfg['arms']==['prompt_only','paired'] and cfg['seeds']==[21341,21342,21343]
          and tuple(cfg['writable'])==learn.old.NAMES and
          not any(cfg[k] for k in ('promotion','live','confirmation','external')),'Invalid rollout scope')
    task.jobs()
    files=[DESIGN,PLAN,task.PLAN,task.AUTH,task.SCHEDULE,clone.LOCK,clone.FROZEN,
           release_refit.FROZEN,release_refit.AUTH,clone.signed.RESULT,clone.signed.PROBE,
           HERE/'continuation.py',HERE/'continuation_teacher.py',HERE/'continuation_data.py',
           HERE/'continuation_fit.py',HERE/'continuation_learn.py',HERE/'continuation_metrics.py',
           HERE/'tests/test_continuation_fit.py',HERE/'coord_fit.py',HERE/'coord_data.py',
           HERE/'coord_learn.py',HERE/'opening_analysis.py',HERE/'release_fit.py',
           HERE/'release_data.py',HERE/'release_actor.py',ROOT/'training/revision_v2/features.py',
           ROOT/'training/revision_v2/imitate.py',ROOT/'training/revision_v2/control_data.py',
           ROOT/'training/revision_v21/actors.py',ROOT/'training/revision_v21/events.py']
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),training=False,promotion=False,
            live=False,external=False,confirmation=False))


def permit():
    verify(ROOT,load(AUTH)['sources'])
    check(not LOCK.exists() and not STORE.exists(),'Already admitted')
    rows=task.jobs()
    proof=load(task.RESULT)
    book=task.ledger.authorize(task.CYCLE,task.previous())
    check(proof['head']==book.head and proof['authority']==digest(task.AUTH) and
          proof['blind']==digest(task.BLIND) and proof['summary']==task.summary(proof['records'])
          and proof['summary']['permits_learning_study'] and not proof['external']
          and not proof['promotion'] and proof['assisted'] and not proof['task_credit'],
          'No informative continuations')
    sources={r['slot']:r for r in proof['records']}
    check(set(sources)==set(book.slots)=={r['slot'] for r in rows} and
          all(sources[k]['seal']==v.payload for k,v in book.sources.items()),'Lost source')
    demos,_=clone.data.sources()
    groups=sorted({r['group'] for r in rows})
    check(len(groups)==4 and set(groups).isdisjoint(r['group'] for r in demos),'Parent leakage')
    directory,weights,_=task.past.s.old.components()
    verify(directory,weights)
    check(weights==load(release_refit.FROZEN)['summary']['extra_demo']['weights'],'Parent changed')
    inputs=[AUTH,task.RESULT,task.ledger.locked(task.CYCLE),directory/'bundle.json',
            clone.signed.ledger.locked(clone.signed.CYCLE)]
    # The roster is complete regardless of the RGB answers. This lock exposes
    # only identifiers, authorized use and versions, never a review or outcome.
    publish(LOCK,dict(sources=hashes(inputs),time_ns=time.time_ns(),groups=groups,
            role='actor_rollin_fit',control=weights,head=book.head,live=False,
            external=False,confirmation=False,promotion=False))


def approved():
    lock=load(LOCK)
    verify(ROOT,load(AUTH)['sources'])
    verify(ROOT,lock['sources'])
    check(lock['role']=='actor_rollin_fit' and lock['control']==task.past.s.old.components()[1]
          and not any(lock[k] for k in ('promotion','live','external','confirmation')),'Not a fit source')
    rows=task.jobs()
    book=task.ledger.authorize(task.CYCLE,task.previous())
    check(book.head==lock['head'] and lock['groups']==sorted({r['group'] for r in rows})
          and all(book.slots[r['slot']].parent==r['group'] for r in rows),'Signed parent changed')
    return book,[{k:r[k] for k in ('slot','group','condition')} for r in rows]


def prepare():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('highest')


def cache(create=False,replay=False):
    prepare()
    book,rows=approved()
    models,frame=base.load_models()
    if create:check(not CACHE.exists(),'Existing cache')
    else:
        stamp=load(CACHE)
        check(stamp['lock']==digest(LOCK) and stamp['head']==book.head,'Feature version mismatch')
        verify(FEATURES,stamp['files'])
    result,files=dataset.cache(book,rows,FEATURES,models,frame,
             data.dino() if create or replay else None,write=create)
    # Substitution of a truncated prefix cannot be masked as a no-entry case.
    active={}
    for m in rows:
        k=m['slot']
        f=task.STORE/k
        verify(f,{'motor.bin':load(f/'seal.json')['motor.bin']})
        n=int((np.fromfile(f/'motor.bin',LOG)['stage']==2).sum())
        if n:active[k]=n
    check(active=={s.key:s.end-s.begin for s in result.segments},'Censored recording')
    stamp=dict(head=book.head,lock=digest(LOCK),files=files,assigned=result.starts,absent=result.absent,
               active=active,ticks=len(result.x['b']),training=False,promotion=False,external=False)
    stamp['absent']=list(stamp['absent'])
    if create:publish(CACHE,stamp)
    else:check(stamp==load(CACHE),'Feature metadata changed')
    return models,result


def train(models,demos,practice,held,arm,folder,authority,write):
    cfg=load(PLAN)
    copied=[]
    files={}
    for i,seed in enumerate(cfg['seeds']):
        path=folder/f'P1-{seed}'/'place.pt'
        control=dict(authority=authority,features=digest(CACHE),held=held,seed=seed,mode=arm)
        if write and not path.with_name('started.json').exists():
            publish(path.with_name('started.json'),control)
            model=learn.fit(models[i],i,seed,demos,practice,held,arm,cfg)
            trained.store(model,folder,seed,control)
        copied.append(trained.member(path,models[i],control))
        files[str(path.relative_to(folder))]=digest(path)
    return copied,files


def evidence(cache):
    # Attach response masks for reporting only after freezing the evaluated models.
    info=load(task.RESULT)
    check(info['summary']==task.summary(info['records']) and
          info['head']==load(LOCK)['head'],'Data changed')
    d={r['slot']:r for r in info['records']}
    return {r['slot']:dict(slot=r['slot'],parent=r['group'],condition=r['condition'],
                 present=r['slot'] not in cache.absent,clear=d[r['slot']]['clear'])
                 for r in load(task.SCHEDULE)['rows']}


def attach(table,cache,models,held,name):
    scores=metrics.score(models,cache,held)
    check(set(scores)=={k for k,r in table.items() if r['present'] and
          (held is None or r['parent']==held)},'Incomplete prediction')
    for k,value in scores.items():
        check(name not in table[k],'Multiple predictions for a slot')
        table[k][name]=value


def evaluate(write=False):
    models,practice=cache()
    demos,batch=data.demos(models)
    lock=load(LOCK)
    cfg=load(PLAN)
    check(set(lock['groups']).isdisjoint(s.parent for s in demos.segments),'Cross-role parent')
    reports={}
    checkpoints={}
    outputs=[]
    for index,group in enumerate(lock['groups']):
        reports[group]={}
        for arm in cfg['arms']:
            folder=MODELS/str(index)/arm
            nets,files=train(models,demos,practice,group,arm,folder,digest(LOCK),write)
            checkpoints.update({str((folder/k).relative_to(MODELS)):v for k,v in files.items()})
            reports[group][arm]=clone.report(nets,batch)
            outputs.append((group,arm,nets))
            print('Completed fold',index,arm,flush=True)
    table=evidence(practice)
    attach(table,practice,models,None,'frozen')
    for group,arm,nets in outputs:attach(table,practice,nets,group,arm)
    rows=list(table.values())
    return dict(lock=digest(LOCK),features=digest(CACHE),reports=reports,records=rows,
                checkpoints=checkpoints,summary=metrics.summary(rows,reports),live=False,
                external=False,promotion=False,confirmation=False)


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='permit':permit()
    elif op=='cache':cache(create=True)
    elif op=='replay':cache(replay=True)
    elif op=='fit':
        check(not RESULT.exists(),'Already scored')
        value=evaluate(True)
        publish(RESULT,value)
        print(value['summary'])
    elif op=='verify':check(evaluate()==load(RESULT),'Changed scores')
    else:raise ValueError('Invalid stage')


if __name__=='__main__':main()
