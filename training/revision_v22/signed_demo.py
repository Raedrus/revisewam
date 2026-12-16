"""Fresh, pre-signed training allocation. No performance score or prior trajectory on the fit path."""
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import pickup_frame
from training.revision_v21 import executor,opening,instrument
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from .contracts import ROOT,HERE,OUT,DESIGN,PANEL,PickupV2,load,digest,serial,hashes,check,verify,publish
from . import clearance_demo as d,clearance_replay as replay,entry_replay,instruments,release_ledger as ledger
from . import release_pose as pose
from .carry_client import client
from .response import Logged,End

CYCLE='place-demo'
PLAN=ROOT/'plans/revision-v22-signed-demonstrations.json'
AUTH=d.DESTINATION/'signed-demo-authority.json'
SCHEDULE=d.DESTINATION/'signed-demo-assignments.json'
STORE=OUT/'signed-teacher'
RESULT=d.DESTINATION/'signed-demo-replay.json'
PROBE=d.DESTINATION/'signed-pose-probe.json'


def assign(cfg,arm):
    check(arm in d.teacher.ARMS and cfg['role']=='demo_fit' and cfg['parents']==4 and cfg['trials']==56,
          'Invalid fit plan')
    prior=d.calibrate.previous()
    for path in (d.calibrate.LEDGER,d.entry.SCHEDULE,d.joint.SCHEDULE,d.demo_support.SCHEDULE,d.SCHEDULE):
        prior.update(tuple(r['jitter']) for r in load(path)['rows'])
    rng=random.Random(cfg['seed'])
    rows=[]
    centres=[]
    for _ in range(4):
        while True:
            jitter=[round(rng.uniform(-m,m),4) for m in (2,3,4)]
            if tuple(jitter) not in prior and all(max(abs(np.subtract(jitter,p)))>=1.4 for p in centres):break
        centres.append(jitter)
        group=digest(serial(['signed-place-demo',jitter]))
        for layout in ('IO','OI'):
            goals=[[g.x,g.z] for g in PANEL]
            rng.shuffle(goals)
            for goal in goals:
                rows.append(dict(slot=digest(serial([group,layout,goal])),group=group,jitter=jitter,
                        layout=layout,mode='flat2',gap=16,goal=goal,role='demo_fit',teacher=arm))
    return rows


def register():
    cfg=load(PLAN)
    pilot=load(d.RESULT)
    check(not STORE.exists() and not AUTH.exists() and cfg['design']==digest(DESIGN) and
          not any(cfg[k] for k in ('external','review','promotion','confirmation')) and
          pilot['authority']==digest(d.AUTH) and pilot['assigned']==load(replay.RESULT)['assigned']==112
          and pilot['refit_evidence'] in d.teacher.ARMS,'No eligible exploratory procedure')
    d.jobs()
    rows=assign(cfg,pilot['refit_evidence'])
    actor=load(d.AUTH)['actor']
    files=[PLAN,DESIGN,d.AUTH,d.SCHEDULE,d.RESULT,replay.RESULT,pose.PLAN,pose.LOCK,
           HERE/'signed_demo.py',HERE/'release_ledger.py',HERE/'registry.py',HERE/'tests/test_release_ledger.py',
           HERE/'entry_replay.py',HERE/'clearance_replay.py',ROOT/'training/revision_v21/instrument.py']
    ledger.allocate(CYCLE,PLAN,rows,actor)
    publish(SCHEDULE,dict(rows=rows))
    publish(AUTH,dict(sources=hashes([*files,SCHEDULE,ledger.signed(CYCLE)]),
        role='demo_fit',actor=actor,teacher=pilot['refit_evidence'],time_ns=time.time_ns(),
        external=False,promotion=False,confirmation=False))


def jobs():
    ctx=load(AUTH)
    verify(ROOT,ctx['sources'])
    verify(ROOT,load(pose.LOCK)['sources'])
    d.jobs()
    rows=load(SCHEDULE)['rows']
    check(rows==assign(load(PLAN),ctx['teacher']) and
          load(ledger.signed(CYCLE))['rows']==digest(serial(rows)),'Unsigned allocation')
    return rows


def trial(env,r,actor,optical):
    f=STORE/r['slot']
    claim(f,r,digest(AUTH))
    tr=d.TeachingTrace(Logged(env),f,env.prepare(r),'actor')
    tr.actual=(f/'readback.bin').open('xb',buffering=0)
    tr.variant='both'
    tr.carry=actor
    actor.extra=None
    tr.instrument=optical
    tr.delta=np.asarray(load(opening.FIT)['delta_mm']['arrival'])
    try:status=executor.execute(tr,PickupV2(*r['goal']),actor,'P1')
    except End as stop:
        status=str(stop)
        if status=='training_handoff':status=d.demonstrate(tr,optical,r['teacher'])
    tr.info.update(source='demonstration_suffix',role=r['role'],place_source=r['teacher'],
                   upstream_only=actor.identity)
    tr.finish(status)
    return status


def worker(layout):
    cv2.setNumThreads(1)
    check(layout in ('IO','OI'),'Wrong rack')
    rows=jobs()
    actor_id=load(AUTH)['actor']
    book=ledger.Recorder(CYCLE,PLAN,rows,actor_id,STORE)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),client() as actor,instruments.isolated(motor=load(d.WEIGHTS),
             calibration=load(d.calibrate.RESULT)['radius']) as optical:
        check(actor.identity==actor_id,'Actor change')
        free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        check(host_available()>=14000 and free>=12000 and shutil.disk_usage(OUT).free>20_000_000_000,
              'Resource floor')
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,r in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Pause before lease')
            status=trial(env,r,actor,optical)
            book.capture(r['slot'],status)
            print('SIGNED DEMO',layout,i+1,len(todo),status,flush=True)


def close():
    rows=jobs()
    ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['actor'],STORE).finish()


def reconstruct(row,actor,optical,book):
    f=STORE/row['slot']
    check(book.sources[f.name].payload==digest(f/'seal.json') and consumed(f,row,digest(AUTH)),
          'Unverified fit source')
    m=unpack(f/'motion.npz')
    info=load(f/'outcome.json')
    cmd=load(f/'command.json')
    crops=unpack(f/'images.npz')['crops']
    writes=replay.written(f,m)
    xyz,axis=pickup_frame(camera(f/'start-workspace.png'),camera(f/'start-wrist.png'),m['q'][0])
    check(actor.identity==info['actor']==load(AUTH)['actor'] and info['source']=='demonstration_suffix'
          and info['place_source']==row['teacher'] and cmd['goal']==row['goal'] and not info['assistance']
          and np.array_equal(cmd['local']['tab_xyz'],xyz) and np.array_equal(cmd['local']['tab_axis'],axis),
          'Wrong upstream goal or actor')
    actor.extra=entry_replay.motor_goal(f,m,dict(row,arm='both'),info,optical)
    log=np.fromfile(f/'motor.bin',executor.LOG)
    current=None
    prefix=(item for item in instrument.packets(f,m,info,cmd,crops) if item[0].stage<2)
    for (p,pixel,applied),r in zip(prefix,log,strict=True):
        if current!=p.stage:
            check((current,p.stage) in ((None,0),(0,1)),'Repeated invocation')
            current=p.stage
            count=0
        raw,key=actor.predict(p,pixel,'P1')
        target,code,why,count,override=executor.guarded(p.q[-1],raw,p.stage,'P1',count)
        check(r['sha'].tobytes().hex()==key and np.array_equal(raw,r['raw']) and r['stage']==p.stage
              and r['reason']==why and not override and not r['override'] and np.array_equal(target,r['target'])
              and applied==(code!=2 and count<5) and (not applied or np.array_equal(target,writes[p.tick])),
              'Different learned command')
    t=info['boundaries'].get('arrival')
    n=int((m['stage']==2).sum())
    if t is not None:
        value=optical('arrival',camera(f/'arrival-wrist.png'),camera(f/'arrival-workspace.png'),m['q'][t-4:t+1])
        gate=load(f/'admission.json')
        check(t==gate['tick'] and all(value[k]==gate[k] for k in ('measurement','decision'))
              and (value['decision']['admit'] is True)==bool(n),'Changed handoff')
    if n:
        check(t is not None and d.reconstruct(f,m,info)==n and len(writes)==t+n+45,'Teacher mismatch')
    return dict(slot=f.name,group=row['group'],seal=digest(f/'seal.json'),count=n,
                calls=len(log),writes=len(writes),status=info['status'])


def audit():
    rows=jobs()
    book=ledger.authorize(CYCLE)
    cv2.setNumThreads(1)
    records=[]
    with client() as actor,instruments.isolated(motor=load(d.WEIGHTS),
             calibration=load(d.calibrate.RESULT)['radius']) as optical:
        order=rows.copy()
        random.Random(22447).shuffle(order)
        for i,row in enumerate(order):
            records.append(reconstruct(row,actor,optical,book))
            print('VERIFIED',i+1,flush=True)
    publish(RESULT,dict(records=records,authority=digest(AUTH),head=book.head,
                       signed=digest(ledger.locked(CYCLE)),role='demo_fit',external=False))


def probe():
    rows=jobs()
    book=ledger.authorize(CYCLE)
    result=load(RESULT)
    check(result['head']==book.head and result['authority']==digest(AUTH) and
          result['signed']==digest(ledger.locked(CYCLE)) and {r['slot'] for r in rows}==
          {r['slot'] for r in result['records']} and len(result['records'])==56,'Incomplete replay')
    samples=[]
    for record in result['records']:
        f=STORE/record['slot']
        check(digest(f/'seal.json')==book.sources[f.name].payload==record['seal'],'Different signed fit')
        if record['count']:
            sample=pose.extract(f)
            if sample is not None:samples.append((record['group'],sample))
    arm=load(AUTH)['teacher']
    stats,model=pose.folds(samples)
    publish(PROBE,dict(role='demo_fit',scores={arm:stats},context=dict(arm=arm,model=model)
                       if stats['passed'] else None,replay=digest(RESULT),authority=digest(AUTH),
                       head=book.head,assigned=len(rows),promotion=False))
    print(stats,flush=True)


stages={'register':register,'close':close,'audit':audit,'probe':probe}


if __name__=='__main__':
    if sys.argv[1] in stages:stages[sys.argv[1]]()
    else:
        try:worker(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
