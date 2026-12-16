"""Separate on-task grip revision rehearsal. No evaluator or reviewer calls, no promotion."""
from dataclasses import asdict
from contextlib import ExitStack
import os,time,sys,traceback,shutil,random
import cv2
import numpy as np
from .common import *
from . import practice,ledger,live,port,revised_port
from training.revision_v22.registry import Allocation,Registry,envelope
from training.revision_v22.journal import Journal
from training.revision_v22.response import Logged
from training.revision_v2.collect import lease
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available

PLAN2=ROOT/'plans/revision-v225-stream.json'
DESIGN2=REPORT/'stream-design.json'
FIT='v225-encounters'
TEST='v225-later'
MEMORY=REPORT/'stream-bank.json'
REVISED=revised_port.BUNDLE
RESULT2=REPORT/'stream-result.json'


def assignments(cycle):return REPORT/(cycle+'-jobs.json')
def auth(cycle):return REPORT/(cycle+'-authority.json')
def directory(cycle):return BASE/cycle
def reviewed(cycle):return REPORT/(cycle+'-replay.json')
def lane(cycle):return 'pickup' if cycle==FIT else 'route'
def use(cycle):return 'fit' if cycle==FIT else 'screen'
def role(cycle):return 'repair_fit' if cycle==FIT else 'intervention_test'


def history(cycle):
    check(cycle in (FIT,TEST),'Unknown stream role')
    prior=live.history()
    parents=(*prior,ledger.authorize(live.CYCLE2,prior))
    if cycle==TEST:parents=(*parents,ledger.authorize(FIT,parents))
    return parents


def schedule(cycle):
    cfg=load(PLAN2)
    check(cycle in (FIT,TEST) and cfg['model_plan']==digest(live.PROTOCOL) and
          not any(cfg[k] for k in ('confirmation','promotion','privileged','seating')),'Invalid stream plan')
    source=[SCHEDULE,live.ALLOCATION]+([assignments(FIT)] if cycle==TEST else [])
    rng=random.Random(cfg['seed'][cycle]+1)
    rows=[]
    for draw,(jitter,key) in enumerate(practice.parents(8,cfg['seed'][cycle],cycle,source)):
        layout=('IO','OI')[draw%2]
        arms=['parent'] if cycle==FIT else ['parent','candidate']
        rng.shuffle(arms)
        for arm in arms:
            rows.append(dict(layout=layout,slot=digest(serial([cycle,key,arm])),group=key,jitter=jitter,
                role=role(cycle),mode='free',gap=None,arm=arm,draw=draw))
    return rows


def register(cycle):
    check(not any(path.exists() for path in (auth(cycle),assignments(cycle),ledger.signed(cycle),
          directory(cycle))),'No repeat')
    verify(ROOT,load(DESIGN2)['sources'])
    check(load(DESIGN2)['plan']==digest(PLAN2) and live.LOCK.exists() and
          load(DESIGN2)['created']<load(live.LOCK)['time'],'Separate prior experiment required')
    if cycle==FIT:check(not MEMORY.exists(),'Fresh memory required')
    else:check(load(REVISED)['update']==digest(MEMORY),'Unsealed correction')
    rows=schedule(cycle)
    prior=history(cycle)
    parent=digest(port.BUNDLE)
    versions=dict(parent=parent)
    if cycle==TEST:versions.update(candidate=digest(REVISED))
    bundle=digest(serial(versions))
    signer=ledger.private()
    public=signer.public_key().public_bytes_raw()
    items=tuple(Allocation(r['slot'],r['group'],r['role'],lane(cycle),cycle,bundle,digest(serial(r['jitter']))) for r in rows)
    head=prior[-1].head
    stamp=time.time_ns()
    scope=digest(serial([digest(PLAN2),digest(serial(rows))]))
    sig=signer.sign(envelope('allocation',scope,head,stamp,items))
    book=Registry(public,scope,head,stamp,items,sig,prior=prior)
    publish(ledger.signed(cycle),dict(cycle=cycle,scope=scope,plan=digest(PLAN2),rows=digest(serial(rows)),
          bundle=bundle,public=public.hex(),created=stamp,parent=head,root=book.root,
          allocations=[asdict(x) for x in items],signature=sig.hex()))
    publish(assignments(cycle),dict(rows=rows))
    files=[ledger.signed(cycle),port.BUNDLE,PLAN2,assignments(cycle),DESIGN2,live.AUTHORITY]
    if cycle==TEST:files.extend([MEMORY,REVISED,reviewed(FIT)])
    publish(auth(cycle),dict(versions=versions,bundle=bundle,registered=time.time_ns(),
        sources={**load(DESIGN2)['sources'],**load(live.AUTHORITY)['sources'],**hashes(files)}))


def jobs(cycle):
    verify(ROOT,load(auth(cycle))['sources'])
    rows=load(assignments(cycle))['rows']
    check(rows==schedule(cycle) and len(rows)==(8 if cycle==FIT else 16),'Wrong roster')
    return rows


def recorder(cycle,rows):
    return ledger.Recorder(cycle,PLAN2,rows,load(auth(cycle))['bundle'],directory(cycle),history(cycle))


def book(cycle):
    b=ledger.authorize(cycle,history(cycle))
    b.authorize(role(cycle),use(cycle),lane(cycle),tuple(b.slots),cycle=cycle,expected=b.head)
    return b


def execute(folder,r,env,model):
    tr=live.b.Trace(Logged(env),folder,env.prepare(r),'actor',native=True)
    record=Journal(folder/'decisions.jsonl',model.identity)
    with (folder/'readback.bin').open('xb',buffering=0) as tr.actual:
        try:status=live.perform(tr,model,'world',record)
        finally:record.close()
        tr.info.update(head=record.head,role=r['role'])
        tr.finish(status)
    check(len(tr.targets)==len(tr.env.rows),'Missing readback')
    return status


def clients(stack,cycle):
    d={'parent':stack.enter_context(port.client())}
    if cycle==TEST:d['candidate']=stack.enter_context(revised_port.client())
    check({k:v.identity for k,v in d.items()}==load(auth(cycle))['versions'],'Changed models')
    return d


def run(cycle,layout):
    check(layout in ('IO','OI'),'Wrong fixture')
    rows=jobs(cycle)
    reg=recorder(cycle,rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in reg.book.sources]
    if not todo:return
    live.b.roll.resource_check()
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),ExitStack() as stack:
        models=clients(stack,cycle)
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v221.candidate_b import make
        env=make(layout)
        for r in todo:
            check(host_available()>=5000 and shutil.disk_usage(BASE).free>15_000_000_000,'Pause before lease')
            f=directory(cycle)/r['slot']
            claim(f,r,digest(auth(cycle)))
            status=execute(f,r,env,models[r['arm']])
            reg.capture(r['slot'],status)
            print('SIGNED',cycle,layout,len(reg.records),len(rows),flush=True)


def close(cycle):
    if not ledger.locked(cycle).exists():recorder(cycle,jobs(cycle)).finish()
    sealed=book(cycle)
    for row in jobs(cycle):
        k=row['slot']
        f=directory(cycle)/k
        check(consumed(f,row,digest(auth(cycle))) and sealed.sources[k].payload==digest(f/'seal.json'),
            'Incomplete source')


if __name__=='__main__':
    cycle,op=sys.argv[1:]
    if op=='register':register(cycle)
    elif op=='close':close(cycle)
    else:
        try:run(cycle,op)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
