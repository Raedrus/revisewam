"""Separate policy-only practice. There is no teacher, task score or model update on a live call."""
from contextlib import contextmanager,ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v21 import executor,opening
from training.revision_v21.recovery import host_available
from training.revision_v21.journal import claim,consumed
from . import signed_demo as signed,release_ledger as ledger,clearance_demo as d,release_client as motor,calibrate,entry,joint,instruments
from .contracts import ROOT,HERE,DESIGN,PANEL,PickupV2,OUT,check,load,digest,hashes,serial,verify,publish
from .carry_client import client
from .fit_identified import WEIGHTS
from .response import End,Logged

REPORT=d.DESTINATION
AUTH=REPORT/'rollin-authority.json'
SCHEDULE=REPORT/'rollin-assignments.json'
STORE=OUT/'release-rollin'
PLAN=ROOT/'plans/revision-v22-placement-rollin.json'
FIT=REPORT/'clone-fit.json'
FOLDER=OUT/'release-fit/optical_frame'
CONTEXT=signed.PROBE
CYCLE='place-practice'
PARITY=REPORT/'decoder-parity.json'


def new_groups(seed,n,additional=()):
    used=calibrate.previous()
    for file in (calibrate.LEDGER,entry.SCHEDULE,joint.SCHEDULE,d.demo_support.SCHEDULE,d.SCHEDULE,signed.SCHEDULE,*additional):
        used.update(tuple(r['jitter']) for r in load(file)['rows'])
    rng=random.Random(seed)
    parents={tuple(r['jitter']) for r in load(signed.SCHEDULE)['rows']}
    for file in additional:parents.update(tuple(r['jitter']) for r in load(file)['rows'])
    for _ in range(n):
        while True:
            jitter=[round(rng.uniform(-v,v),4) for v in (2,3,4)]
            if all(max(abs(np.subtract(jitter,p)))>=1.4 for p in parents):break
        parents.add(tuple(jitter))
        check(tuple(jitter) not in used,'Repeated parent')
        used.add(tuple(jitter))
        yield jitter,digest(serial(['motor22',jitter]))


def assign(cfg):
    check(cfg['parents']==3 and cfg['trials']==42 and cfg['role']=='actor_rollin_fit','Changed allocation')
    rows=[]
    rng=random.Random(cfg['seed']+1)
    for jitter,group in new_groups(cfg['seed'],cfg['parents']):
        for layout in ('IO','OI'):
            goals=[[x.x,x.z] for x in PANEL]
            rng.shuffle(goals)
            for goal in goals:
                rows.append(dict(slot=digest(serial([group,layout,goal])),group=group,jitter=jitter,
                    layout=layout,mode='flat2',gap=16,goal=goal,role='actor_rollin_fit',arm='both'))
    check(len({r['slot'] for r in rows})==42,'Lost start')
    return rows


@contextmanager
def bank(source,weights,regression):
    with ExitStack() as stack:
        upstream=stack.enter_context(client())
        check(upstream.identity==load(entry.AUTH)['actors']['arrival'],'Wrong GRASP or CARRY')
        area=Path(stack.enter_context(TemporaryDirectory(prefix='release22-')))
        place=motor.ReleaseClient(area,source,weights,regression)
        stack.callback(place.close)
        sensor=stack.enter_context(instruments.isolated(motor=load(WEIGHTS),
                                       calibration=load(calibrate.RESULT)['radius']))
        yield joint.Actors(upstream,place),sensor


def components():
    fit=load(FIT)
    ctx=load(CONTEXT)['context']
    check(fit['rollin_prerequisite'] is True and not fit['promotion'] and not fit['actor_qualified']
          and ctx is not None and load(PARITY)['n']==32,'Missing clone or parity evidence')
    lock=REPORT/'clone-authority.json'
    verify(ROOT,load(lock)['sources'])
    verify(ROOT,load(PARITY)['sources'])
    check(fit['authority']==digest(lock),'Unbound clone')
    return FOLDER,fit['summary']['optical_frame']['weights'],ctx['model']


def register():
    cfg=load(PLAN)
    check(not STORE.exists() and not AUTH.exists() and cfg['design']==digest(DESIGN) and
          not any(cfg[k] for k in ('promotion','confirmation','external','review','fit_online')),
          'Invalid authority')
    joint.verify_plan()
    rows=assign(cfg)
    with bank(*components()) as (actors,_):
        identity=actors.identity
    ledger.allocate(CYCLE,PLAN,rows,identity,(ledger.authorize(signed.CYCLE),))
    publish(SCHEDULE,dict(rows=rows))
    sources=[ledger.signed(CYCLE),ledger.locked(signed.CYCLE),HERE/'release_ledger.py',SCHEDULE,PLAN,DESIGN,FIT,CONTEXT,PARITY,FOLDER/'bundle.json',d.AUTH,d.SCHEDULE,
             HERE/'release_rollin.py',HERE/'release_client.py',HERE/'tests/test_release_rollin.py',
             HERE/'joint.py',HERE/'entry.py',HERE/'carry_client.py',HERE/'motor.py',
             ROOT/'training/revision_v21/executor.py',WEIGHTS,opening.FIT,*motor.runtime_files(),
             *instruments.sources()]
    publish(AUTH,dict(sources=hashes(sources),actor=identity,role=cfg['role'],
                      external=False,confirmation=False,promotion=False,registered_ns=time.time_ns()))


def jobs():
    ctx=load(AUTH)
    verify(ROOT,ctx['sources'])
    rows=load(SCHEDULE)['rows']
    check(ctx['role']=='actor_rollin_fit' and not ctx['external'] and not ctx['promotion']
          and not ctx['confirmation'] and rows==assign(load(PLAN)),'Enrollment mismatch')
    joint.verify_plan()
    return rows


def execute(env,row,f,actors,sensor):
    wrapper=Logged(env)
    tr=joint.JointTrace(wrapper,f,env.prepare(row),'actor')
    tr.actual=(f/'readback.bin').open('xb',buffering=0)
    tr.variant='both'
    tr.instrument=sensor
    tr.carry=actors.transit
    tr.carry.extra=None
    actors.started=False
    actors.place.features=None
    tr.delta=np.asarray(load(opening.FIT)['delta_mm']['arrival'])
    tr.info.update(role=row['role'],carry_variant='both',bundle=actors.identity)
    def admit(w,q):
        check(w is tr.views[1] and np.array_equal(q,tr.q[-1]) and tr.frames[-1]==len(tr.targets)
              and tr.stage==1 and not actors.started,'Noncausal placement')
        value=sensor('arrival',w,tr.views[0],np.stack(tr.q[-5:]))
        publish(f/'admission.json',dict(value,tick=len(tr.targets),issued_ns=time.time_ns()))
        if value['decision']['admit'] is True:
            actors.place.features=value['measurement']['parameters'][:6]
        return value['decision']['admit']
    with patch.object(executor,'arrival',admit):
        try:status=executor.execute(tr,PickupV2(*row['goal']),actors,'P1')
        except End as exc:status=str(exc)
    tr.finish(status)
    check(len(wrapper.rows)==len(tr.targets) and (not actors.started or tr.info['arrived'] is True),
          'Readback or eligibility')
    return status


def resource_check():
    free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
         '--format=csv,noheader,nounits'],text=True).strip())
    check(host_available()>=14000 and free>=12000 and shutil.disk_usage(OUT).free>20_000_000_000,
          'Insufficient reserves')


def worker(layout):
    check(layout in ('IO','OI'),'Unknown layout')
    rows=jobs()
    book=ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['actor'],STORE,(ledger.authorize(signed.CYCLE),))
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),bank(*components()) as (actors,sensor):
        check(actors.identity==load(AUTH)['actor'],'Policy drift')
        resource_check()
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,row in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Pause before lease')
            f=STORE/row['slot']
            claim(f,row,digest(AUTH))
            status=execute(env,row,f,actors,sensor)
            book.capture(row['slot'],status)
            print('ROLLIN',layout,i+1,len(todo),status,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    elif sys.argv[1:]==['close']:
        ledger.Recorder(CYCLE,PLAN,jobs(),load(AUTH)['actor'],STORE,(ledger.authorize(signed.CYCLE),)).finish()
    else:
        try:worker(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
