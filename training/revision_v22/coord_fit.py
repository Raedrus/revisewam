"""Four held-parent P1 fits with one prespecified correction comparison."""
from copy import deepcopy
import io
import sys
import time
import cv2
import torch
from . import coord_data as data,coord_queries as q,coord_learn as learn,coord_metrics as metrics
from . import release_fit as old,release_refit,opening_analysis
from .contracts import ROOT,HERE,DESIGN,OUT,load,check,hashes,verify,publish,digest

PLAN=ROOT/'plans/revision-v22-coordination-fit.json'
AUTH=q.study.REPORT/'fit-authority.json'
LOCK=q.study.REPORT/'fit-inputs.json'
RESULT=q.study.REPORT/'fit-results.json'
STORE=OUT/'coordination-fit'


def register():
    cfg=load(PLAN)
    check(not q.study.RESULT.exists() and not any(p.exists() for p in (STORE,AUTH,LOCK,RESULT))
          and cfg['design']==digest(DESIGN) and cfg['role']=='actor_rollin_fit'
          and cfg['arms']==['prompt_only','paired'] and cfg['seeds']==[21341,21342,21343]
          and tuple(cfg['writable'])==learn.NAMES and
          not any(cfg[k] for k in ('promotion','live','confirmation','external')),'Ineligible or late fit')
    verify(ROOT,load(q.AUTH)['sources'])
    q.study.jobs()
    inputs=[PLAN,DESIGN,q.study.AUTH,q.AUTH,q.PLAN,q.study.PLAN,q.study.SCHEDULE,
            old.LOCK,old.FROZEN,release_refit.FROZEN,release_refit.AUTH,
            HERE/'coord_data.py',HERE/'coord_learn.py',HERE/'coord_metrics.py',HERE/'coord_fit.py',
            HERE/'tests/test_coord_fit.py',HERE/'release_actor.py',HERE/'release_data.py',
            HERE/'release_refit.py',HERE/'release_fit.py',HERE/'opening_analysis.py',
            ROOT/'training/revision_v2/imitate.py',ROOT/'training/revision_v2/features.py',
            ROOT/'training/revision_v2/control_data.py',ROOT/'training/revision_v21/actors.py']
    publish(AUTH,dict(sources=hashes(inputs),time_ns=time.time_ns(),role=cfg['role'],
                      training_permit=False,live=False,promotion=False,external=False,confirmation=False))


def admit():
    check(not STORE.exists() and not LOCK.exists(),'Already admitted')
    verify(ROOT,load(AUTH)['sources'])
    query=load(q.RESULT)
    check(q.evaluate()==query and query['summary']['eligible'],'Insufficient corrections')
    base,weights,_=q.study.s.old.components()
    verify(base,weights)
    check(weights==load(release_refit.FROZEN)['summary']['extra_demo']['weights'],'Wrong base')
    rows,_,book=q.source()
    demos,_=data.release_data.sources()
    check({r['group'] for r in rows}.isdisjoint({r['group'] for r in demos}),'Sibling reuse')
    files=[AUTH,q.RESULT,q.study.RESULT,q.study.ledger.locked(q.study.CYCLE),base/'bundle.json',
           old.signed.RESULT,old.signed.AUTH,old.signed.PROBE,old.signed.ledger.locked(old.signed.CYCLE)]
    publish(LOCK,dict(sources=hashes(files),head=book.head,weights=weights,role='actor_rollin_fit',
                      groups=sorted({r['group'] for r in rows}),time_ns=time.time_ns(),live=False,
                      promotion=False,external=False,confirmation=False))


def inputs():
    lock=load(LOCK)
    verify(ROOT,lock['sources'])
    verify(ROOT,load(AUTH)['sources'])
    check(lock['head']==load(q.RESULT)['head'] and lock['weights']==q.study.s.old.components()[1]
          and lock['role']=='actor_rollin_fit' and not lock['live'],'No fit authority')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cv2.setNumThreads(1)
    models,frame=opening_analysis.load_models()
    practice,err=data.learner(models,frame)
    demos,batch=data.demos(models)
    check(set(lock['groups'])=={e.parent for e in practice.segments} and
          set(lock['groups']).isdisjoint({e.parent for e in demos.segments}),
          'Incorrect preparation or unsupported fold')
    print('Signed training observations',len(practice.x['b']),len(demos.x['b']),err,flush=True)
    return models,practice,demos,batch,err


def store(model,directory,seed,control):
    buffer=io.BytesIO()
    torch.save({k:t.cpu() for k,t in model.state_dict().items()},buffer)
    path=directory/f'P1-{seed}'/'place.pt'
    publish(path,buffer.getvalue())
    publish(path.with_name('done.json'),dict(control,model=digest(path)))


def member(path,base,control):
    check(load(path.with_name('started.json'))==control and
          load(path.with_name('done.json'))==dict(control,model=digest(path)),'Interrupted checkpoint')
    model=deepcopy(base)
    model.load_state_dict(torch.load(path,weights_only=True,map_location='cuda'),strict=True)
    learn.fixed(model,base)
    return model


def train_fold(models,demos,practice,group,mode,cfg,folder,authority,write):
    results=[]
    refs={}
    for i,seed in enumerate(cfg['seeds']):
        dest=folder/f'P1-{seed}'/'place.pt'
        receipt=dict(authority=authority,held=group,seed=seed,mode=mode)
        if write and not dest.with_name('started.json').exists():
            publish(dest.with_name('started.json'),receipt)
            m=learn.fit(models[i],i,seed,demos,practice,group,mode,cfg)
            store(m,folder,seed,receipt)
        results.append(member(dest,models[i],receipt))
        refs[str(dest.relative_to(folder))]=digest(dest)
    return results,refs


def evaluate(write=False):
    cfg=load(PLAN)
    models,practice,demos,batch,err=inputs()
    labels={r['slot']:r for r in load(q.RESULT)['records']}
    prompt={r['pair'] for r in labels.values() if r['prompt_open']}
    table={}
    for row in load(q.study.SCHEDULE)['rows']:
        k=row['slot']
        item=labels[k]
        table[k]=dict(slot=k,parent=item['group'],arm=row['condition'],present=k not in practice.absent,
                    prompt_open=item['prompt_open'],paired_abort=item['rise_abort'] and item['pair'] in prompt)
    registered=load(LOCK)
    checkpoints={}
    reports={}
    for idx,held in enumerate(registered['groups']):
        reports[held]={}
        def score(nets,key):
            values=metrics.assess(nets,practice,held)
            check(set(values)=={k for k,r in table.items() if r['present'] and r['parent']==held},
                  'Incomplete held-out predictions')
            for k,value in values.items():
                check(key not in table[k],'Repeated fold')
                table[k][key]=value
        score(models,'parent_policy')
        for mode in cfg['arms']:
            folder=STORE/str(idx)/mode
            group,paths=train_fold(models,demos,practice,held,mode,cfg,folder,digest(LOCK),write)
            checkpoints.update({str((folder/n).relative_to(STORE)):v for n,v in paths.items()})
            reports[held][mode]=old.report(group,batch)
            score(group,mode)
            print('FOLD',idx,mode,flush=True)
    rows=list(table.values())
    return dict(authority=digest(LOCK),records=rows,teaching=reports,checkpoints=checkpoints,
                parent_error=err,summary=metrics.summary(rows,reports),
                promotion=False,confirmation=False,external=False,live=False)


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='admit':admit()
    elif op=='fit':
        check(not RESULT.exists(),'Already completed')
        data=evaluate(True)
        publish(RESULT,data)
        print(data['summary'])
    elif op=='verify':check(evaluate()==load(RESULT),'Prediction drift')
    else:raise ValueError('Unknown fit stage')


if __name__=='__main__':main()
