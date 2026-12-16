"""Fresh M2 development. Compare response fit and movement support on identical assignments."""
from collections import Counter
from pathlib import Path
import os
import sys
import random
import shutil
import time
import traceback
import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v21 import contrast_collect,executor
from training.revision_v21.recovery import host_available
from training.revision_v21.journal import claim
from . import carry_range as prev,carry_port_package as package,release_ledger as ledger
from .contracts import ROOT,OUT,HERE,DESIGN,PickupV2,digest,serial,publish,load,check,hashes,verify

CYCLE='carry-choice-validation'
STORE=OUT/CYCLE
REPORT=ROOT/'reports/revision-v22-carry-choice-20261215'
PLAN=ROOT/'plans/revision-v22-carry-choice-live.json'
SCHEDULE=REPORT/'assignments.json'
AUTH=REPORT/'authority.json'
RESULT=REPORT/'result.json'
ARMS=package.port.ARMS
HISTORY=(*prev.HISTORY,prev.SCHEDULE)


def previous():
    prior=prev.previous()
    return (*prior,ledger.authorize(prev.CYCLE,prior))


def assign(cfg):
    check(cfg['design']==digest(DESIGN) and cfg['role']=='actor_valid' and tuple(cfg['arms'])==ARMS
          and cfg['parents']==6 and cfg['trials']==144 and not any(cfg[k] for k in
          ('training','external','promotion','confirmation','routing','place')),'Wrong scope')
    rows=[]
    rng=random.Random(cfg['seed']+1)
    for jitter,g in prev.space.draw(cfg['seed'],6,HISTORY):
        for rack in ('IO','OI'):
            controls=[(z,a) for z in (13,17) for a in ARMS]
            rng.shuffle(controls)
            for z,a in controls:
                pair=digest(serial([CYCLE,g,rack,z]))
                rows.append(dict(role=cfg['role'],slot=digest(serial([pair,a])),match=pair,group=g,
                    layout=rack,arm=a,goal=[32,z],jitter=jitter,mode='flat2',gap=16))
    check(len({r['slot'] for r in rows})==144 and set(Counter(r['match'] for r in rows).values())=={6},
          'Incomplete controls')
    return rows


def film(rows):
    return [[next(r['slot'] for r in rows if r['group']==rows[0]['group'] and r['layout']==rack and
            r['goal']==[32,z] and r['arm']==a) for a in ('previous','prior_same_support','both')]
            for rack in ('IO','OI') for z in (13,17)]


def bundle():
    return digest(serial([load(prev.AUTH)['actor'],digest(package.RESULT),digest(package.AUTH)]))


def register():
    check(not any(p.exists() for p in (AUTH,SCHEDULE,STORE,ledger.signed(CYCLE))),'Already enrolled')
    rows=assign(load(PLAN))
    prev.roll.resource_check()
    prev.jobs()
    proof=package.port.REPORT/'verification.json'
    verify(ROOT,load(proof)['artifacts'])
    manifest=load(package.RESULT)
    check(manifest['package']==digest(package.AUTH) and len(manifest['cases'])==96 and
          manifest['commands']==544 and load(proof)['replay'],'No response preflight')
    with package.isolated(),prev.response.client() as actor:
        check(actor.identity==load(prev.AUTH)['actor'],'Different actor')
        prev.roll.resource_check()
    ledger.allocate(CYCLE,PLAN,rows,bundle(),previous())
    publish(SCHEDULE,dict(rows=rows,film=film(rows)))
    files=[DESIGN,PLAN,SCHEDULE,prev.AUTH,prev.SCHEDULE,prev.REPORT/'verification.json',
           package.AUTH,proof,package.RESULT,ledger.signed(CYCLE),ledger.locked(prev.CYCLE),
           HERE/'carry_choice_live.py',HERE/'tests/test_carry_choice_live.py',
           HERE/'carry_range.py',HERE/'carry_port.py',HERE/'carry_port_package.py',*package.runtime_files(),
           *(ROOT/k for k in load(prev.AUTH)['sources'])]
    publish(AUTH,dict(sources=hashes(files),bundle=bundle(),actor=load(prev.AUTH)['actor'],
            role='actor_valid',created=time.time_ns(),training=False,external=False,promotion=False,
            confirmation=False,routing=False))


def jobs():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    rows=assign(load(PLAN))
    cert=load(ledger.signed(CYCLE))
    check(auth['role']=='actor_valid' and auth['bundle']==bundle()==cert['bundle'] and
          cert['rows']==digest(serial(rows)) and cert['plan']==digest(PLAN) and
          load(SCHEDULE)==dict(rows=rows,film=film(rows)),'Inconsistent schedule')
    return rows


def recorder(rows):return prev.Recorder(CYCLE,PLAN,rows,bundle(),STORE,previous())


def select(call,arm):
    check(arm in ARMS,'Unsupported arm')
    proposal=call['proposals']
    if 'reason' in proposal:return dict(reason=proposal['reason'])
    check(set(proposal['arms'])==set(ARMS),'Incomplete outputs')
    chosen=proposal['arms'][arm]
    if 'reason' in chosen:return dict(reason=chosen['reason'])
    base=proposal['base']
    v=np.asarray(chosen['extra'],np.float32)
    check(v.shape==(2,) and np.isfinite(v).all() and np.array_equal(v,chosen['extra']) and
          abs(base)<=12 and abs(v[0])<=10 and abs(v[1])<=8 and abs(base+float(v[0]))<=12,'Invalid goal')
    return dict(base_dx_mm=base,requested_extra=v.tolist(),total_dx_mm=base+float(v[0]))


class Trace(prev.Trace):
    def boundary(self,name):
        contrast_collect.Trace.boundary(self,name)
        if name=='arrival':raise prev.response.End('carry_completed')
        if name=='lift' and executor.lift_ok(self.q[-1]):
            call=self.sensor(self.views[1],self.views[0],np.stack(self.q[-5:]))
            chosen=select(call,self.condition)
            publish(self.folder/'pre-carry.json',dict(call=call,selected=chosen,tick=len(self.targets),
                    created=time.time_ns(),policy=self.condition,authority=self.authority))
            if 'reason' in chosen:raise prev.response.End(chosen['reason'])
            self.info.update(chosen)
            self.policy.extra=tuple(chosen['requested_extra'])


class Committed:
    """Bind every CARRY RPC to the pre-motion commitment, including rejected calls."""
    def __init__(self,policy,f):
        self.policy,self.folder=policy,f
        self.identity=policy.identity
        self.extra=None
        self.sha=None

    def predict(self,p,pixel,arm):
        if p.stage==1:
            if self.sha is None:
                record=self.folder/'pre-carry.json'
                commitment=load(record)
                check(commitment['tick']==p.tick and commitment['created']<time.time_ns() and
                      self.extra==tuple(commitment['selected']['requested_extra']),'No pre-motion lock')
                self.sha=digest(record)
                self.policy.extra=self.extra
                publish(self.folder/'invoked.json',dict(tick=p.tick,commitment=self.sha,created=time.time_ns()))
            check(self.policy.extra==self.extra,'Changed goal during motion')
        else:check(p.stage==0 and self.extra is None,'Unexpected stage')
        return self.policy.predict(p,pixel,arm)


def trial(env,r,actor,sensor,key):
    f=STORE/r['slot']
    claim(f,r,key)
    actor.extra=None
    tr=Trace(prev.response.Logged(env),f,env.prepare(r),'actor')
    tr.policy=Committed(actor,f)
    tr.sensor=sensor
    tr.authority=key
    tr.condition=r['arm']
    tr.info.update(role=r['role'])
    with (f/'readback.bin').open('xb',buffering=0) as tr.actual:
        try:status=executor.execute(tr,PickupV2(*r['goal']),tr.policy,'P1')
        except prev.response.End as e:status=str(e)
    check(all(j in (0,1) for j in tr.stages) and len(tr.targets)==len(tr.env.rows),'Extra motion')
    tr.finish(status)
    return status


def worker(layout):
    check(layout in ('IO','OI'),'Unknown layout')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    key=digest(AUTH)
    with lease(1),prev.response.client() as policy,package.isolated() as sensor:
        check(policy.identity==load(AUTH)['actor'],'Actor identity mismatch')
        prev.roll.resource_check()
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,r in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Stop before lease')
            status=trial(env,r,policy,sensor,key)
            book.capture(r['slot'],status)
            print('SIGNED',layout,i+1,len(todo),flush=True)


if __name__=='__main__':
    op=sys.argv[1]
    if op=='register':register()
    elif op=='lock':recorder(jobs()).finish()
    else:
        try:worker(op)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
