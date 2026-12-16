"""Signed fresh action interventions. Predictions run before motion and have no actuator path."""
from pathlib import Path
import os
import random
import shutil
import sys
import traceback
import time
import cv2
import numpy as np
from training.revision_v2 import collect as base,executor,effects,policy
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from training.revision_v22 import roles,release_rollin
from training.revision_v22.response import Logged
from training.revision_v223 import collect as previous
from .common import *
from . import space,ledger,port

MATCH=ROOT/'plans/revision-v2-development.json'


def history():
    return (*previous.history(),previous.ledger.authorize(previous.CYCLE,previous.history(),use='screen'))


def schedule():
    c=cfg()
    parents,bound=space.sample(c)
    rng=random.Random(c['seed']+1)
    rows=[]
    for draw,(jitter,key) in enumerate(parents):
        panel=list(c['actions'])
        rng.shuffle(panel)
        for number,goal in enumerate(panel):
            rows.append(dict(slot=digest(serial([CYCLE,key,goal])),goal=goal,role=c['role'],group=key,
                index=number,draw=draw,jitter=jitter,mode='free',gap=None,layout='tray'))
    check(len(rows)==len({r['slot'] for r in rows})==c['attempts'],'Wrong panel size')
    return dict(rows=rows,nominal_bound=bound)


def register():
    check(not any(p.exists() for p in (STORE,MOTION,SCHEDULE,ledger.signed(CYCLE),ledger.locked(CYCLE),
                BLIND,RESULT)),'No re-enrollment')
    c=cfg()
    frozen()
    check(c['actor']==digest(roles.ACTOR/'bundle.json'),'Wrong motor bundle')
    verify(roles.ACTOR,load(roles.ACTOR/'bundle.json'))
    assignments=schedule()
    files=[PLAN,AUTH,LOCK,DESIGN,MATCH,roles.ACTOR/'bundle.json',previous.AUTH,previous.SCHEDULE,
           previous.ledger.locked(previous.CYCLE),ROOT/'training/revision_v22/entry_audit.py',
           *(ROOT/f for f in load(previous.AUTH)['sources']),
           *(HERE/f for f in ('collect.py','space.py','ledger.py','port.py','audit.py','analysis.py',
                              'tests/test_panel.py'))]
    sources=hashes(files)
    identity=digest(serial([c['actor'],digest(LOCK),digest(PLAN)]))
    ledger.allocate(CYCLE,PLAN,assignments['rows'],identity,history())
    publish(SCHEDULE,assignments)
    sources.update(hashes([SCHEDULE,ledger.signed(CYCLE)]))
    publish(MOTION,dict(registered=time.time_ns(),identity=identity,sources=sources,fit=False,
                        external=False,confirmation=False,routing=False,promotion=False))


def ready():
    frozen()
    auth=load(MOTION)
    verify(ROOT,auth['sources'])
    check(load(SCHEDULE)==schedule() and not any(auth[k] for k in ('fit','external','promotion','confirmation','routing')),
          'Cohort drift')
    return load(SCHEDULE)['rows']


class Observed:
    def __init__(self,broker,shadow,trace):
        self.broker,self.shadow,self.trace=broker,shadow,trace
        self.identity=broker.identity
        self.started=set()

    def predict(self,p,pixel):
        if p.stage==2:raise effects.StopBeforePlace()
        initial=p.stage not in self.started
        if initial:
            check(p.stage==len(self.started) and p.stage in (0,1) and p.tick==len(self.trace.targets),'Invocation')
            key=self.trace.folder
            wire=port.request(p,pixel,self.trace.local)
            forecast=self.shadow(wire)
            path=key/f'forecast-{p.stage}.json'
            publish(path,dict(value=forecast,tick=p.tick,issued_ns=time.time_ns()))
            self.started.add(p.stage)
            timestamp=time.time_ns()
        result=self.broker.predict(p,pixel)
        if initial:
            check(np.allclose(result[2],forecast['entry'],rtol=0,atol=2e-5),'Forecast and actor sensor mismatch')
            publish(key/f'dispatch-{p.stage}.json',dict(proposal_requested_ns=timestamp,
                    forecast=digest(path),actor_input=result[3],first_action=digest(result[0][0].tobytes())))
        return result


class Trace(base.Trace):
    def step(self,target):
        check(self.stage in (0,1),'Extra skill')
        if self.stage!=getattr(self,'written_stage',None):
            proposal=self.folder/f'dispatch-{self.stage}.json'
            publish(self.folder/f'write-{self.stage}.json',dict(proposal=digest(proposal),
                      intent=digest(self.folder/'command.json'),target=target.tolist(),before_ns=time.time_ns()))
            self.written_stage=self.stage
        super().step(target)
        check(np.array_equal(target,self.env.rows[-1]),'Wrong readback')
        self.readback.write(np.asarray(self.env.rows[-1],np.float32).tobytes())


def execute(env,folder,row,broker,shadow):
    trace=Trace(Logged(env),folder,env.prepare(row),'actor')
    agent=Observed(broker,shadow,trace)
    with (folder/'readback.bin').open('xb',buffering=0) as trace.readback:
        try:status=executor.run_policy(trace,PickupV2(*row['goal']),agent)
        except effects.StopBeforePlace:
            check(trace.info['arrived'] and agent.started=={0,1},'Wrong ending')
            status='pickup_only'
    check(len(trace.targets)==len(trace.env.rows) and 0 in agent.started,'Unexpected trace')
    trace.finish(status)
    return status


def recorder(rows):return ledger.Recorder(CYCLE,PLAN,rows,load(MOTION)['identity'],STORE,history())


def acquire():
    rows=ready()
    book=recorder(rows)
    todo=[r for r in rows if r['slot'] not in book.book.sources]
    if not todo:return
    release_rollin.resource_check()
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with base.lease(1),port.forecaster() as shadow:
        broker=executor.Broker(roles.ACTOR)
        try:
            check(broker.identity==cfg()['actor'],'Wrong actor')
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
            from sim.revisewam_v2.preparation import make
            env=make('tray')
            for r in todo:
                check(host_available()>5000 and shutil.disk_usage(BASE).free>15_000_000_000,'Pause before lease')
                folder=STORE/r['slot']
                claim(folder,r,digest(MOTION))
                status=execute(env,folder,r,broker,shadow)
                book.capture(folder.name,status)
                print('SIGNED',len(book.records),len(rows),flush=True)
        finally:broker.close()


def close():
    rows=ready()
    if not ledger.locked(CYCLE).exists():recorder(rows).finish()
    book=ledger.authorize(CYCLE,history(),use='screen')
    check(set(book.sources)=={r['slot'] for r in rows},'Incomplete allocation')
    table={}
    for r in rows:
        k=r['slot']
        f=STORE/k
        check(consumed(f,r,digest(MOTION)) and book.sources[k].payload==digest(f/'seal.json'),'Lost slot')
        table[k]={item.name:digest(item) for item in sorted(f.glob('forecast-*.json'))}
        check('forecast-0.json' in table[k],'No GRASP lock')
    publish(BLIND,dict(rows=table,authority=digest(MOTION),head=book.head,closed=time.time_ns()))
    print('LOCKED',len(table),flush=True)


if __name__=='__main__':
    op=sys.argv[1:]
    if op==['register']:register()
    elif op==['close']:close()
    elif op==['acquire']:
        try:acquire()
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:raise ValueError('Unknown operation')
