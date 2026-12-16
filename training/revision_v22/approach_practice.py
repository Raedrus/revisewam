"""Signed M2 demonstration prefixes. Independent sensor-only request instruction."""
from collections import Counter
import os
import sys
import random
import time
import shutil
import subprocess
import traceback
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from training.revision_v2.replay import camera,unpack
from training.revision_v2.collect import lease
from training.revision_v2.sensors import tip_pose,pickup_frame
from training.revision_v21 import opening,instrument,executor
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from . import release_ledger as ledger,settling_practice as s,refusal_probe as test
from . import clearance_replay as replay,entry_replay,clearance_demo as d,instruments
from . import command_reference as height,clearance_teacher as teacher,release_rollin as roll
from .response import Logged,End
from .carry_client import client
from .demo_support import check_command
from .contracts import ROOT,HERE,DESIGN,OUT,PickupV2,check,verify,load,digest,hashes,serial,publish

CYCLE='approach-practice'
PLAN=ROOT/'plans/revision-v22-approach-practice.json'
STORE=OUT/CYCLE
REPORT=height.observer.REPORT
AUTH=REPORT/'approach-authority.json'
SCHEDULE=REPORT/'approach-assignments.json'
RESULT=REPORT/'approach-replay.json'


def previous():
    # No test results, grade or screen observations. Only signed allocation history.
    return (*test.history(),test.signed_screen())


def assign(cfg):
    check(cfg['role']=='demo_fit' and cfg['parents']==4 and cfg['trials']==48
          and cfg['variations_mm']==[0.,1.,2.],'Unexpected design')
    earlier=(roll.SCHEDULE,s.old.valid.SCHEDULE,s.old.q.SCHEDULE,s.old.paired.SCHEDULE,
             s.old.SCHEDULE,s.SCHEDULE,test.SCHEDULE)
    rows=[]
    rng=random.Random(cfg['seed']+1)
    for jitter,group in roll.new_groups(cfg['seed'],4,earlier):
        for rack in ('IO','OI'):
            variations=[(z,k) for z in (13,17) for k in cfg['variations_mm']]
            rng.shuffle(variations)
            for z,k in variations:
                rows.append(dict(group=group,jitter=jitter,slot=digest(serial([CYCLE,group,rack,z,k])),
                      goal=[12,z],layout=rack,mode='flat2',gap=16,role=cfg['role'],
                      teacher='approach',variation=k))
    check(len({r['slot'] for r in rows})==48,'Incomplete proposal')
    return rows


def register():
    cfg=load(PLAN)
    check(not AUTH.exists() and not STORE.exists() and cfg['design']==digest(DESIGN)
          and not any(cfg[k] for k in ('promotion','external','review','confirmation','training_online')),
          'Unauthorized cohort')
    info=load(height.RESULT)
    verify(ROOT,load(height.AUTH)['sources'])
    check(info['authority']==digest(height.AUTH) and not info['permits_representation_study'] and
          len({r['group'] for r in info['records'] if r['onset'] is None})==1,'No support issue')
    s.jobs()
    rows=assign(cfg)
    actor=load(roll.entry.AUTH)['actors']['arrival']
    bundle=digest(serial([actor,digest(PLAN),digest(HERE/'approach_practice.py')]))
    ledger.allocate(CYCLE,PLAN,rows,bundle,previous())
    publish(SCHEDULE,dict(rows=rows))
    files=[PLAN,DESIGN,SCHEDULE,ledger.signed(CYCLE),ledger.locked(test.CYCLE),s.AUTH,height.AUTH,
           height.RESULT,HERE/'approach_practice.py',HERE/'tests/test_approach_practice.py',
           HERE/'clearance_demo.py',HERE/'demo_support.py',HERE/'clearance_teacher.py',HERE/'entry_replay.py',
           HERE/'settling_practice.py',roll.entry.AUTH,HERE/'refusal_probe.py',HERE/'release_ledger.py']
    publish(AUTH,dict(sources=hashes(files),actor=actor,bundle=bundle,created=time.time_ns(),role='demo_fit',
                      promotion=False,external=False,review=False,confirmation=False,online_fit=False))


def jobs():
    s.jobs()
    a=load(AUTH)
    verify(ROOT,a['sources'])
    rows=load(SCHEDULE)['rows']
    check(a['role']=='demo_fit' and assign(load(PLAN))==rows and
          digest(serial(rows))==load(ledger.signed(CYCLE))['rows'],'Changed cohort')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['bundle'],STORE,previous())


def teach(observe,write,parameters,variation):
    """Restrict the variation to the training arm. No access inside Instructor.step."""
    check(variation in (0.,1.,2.),'Out of scope')
    point,R=teacher.align(parameters,'yaw')
    desired=point.copy()
    desired[2]+=variation*.001
    begin,A,_=tip_pose(observe())
    change=Rotation.from_matrix(R@A.T).as_rotvec()
    supervisor=s.Instructor(parameters)
    for tick in range(150):
        q=observe()
        jaw=supervisor.step(q)
        if supervisor.lost is not None:return 'instruction_lost'
        if tick<30:
            z=(tick+1)/30.
            u=z*z*(3.-2.*z)
            position=begin*(1-u)+np.r_[desired[:2],begin[2]]*u
            orientation=Rotation.from_rotvec(change*u).as_matrix()@A
        else:
            tip=tip_pose(q)[0]
            position=np.r_[desired[:2],max(desired[2],tip[2]-.004)]
            orientation=R
        target=teacher.step_toward(q,position,orientation,jaw)
        check_command(q,target)
        write(target)
        if jaw>=.0225:return 'instruction_requested'
    return 'instruction_horizon'


def demonstrate(tr,optical,variation):
    now=len(tr.targets)
    observation=optical('arrival',tr.views[1],tr.views[0],np.stack(tr.q[-5:]))
    publish(tr.folder/'admission.json',dict(observation,issued=time.time_ns(),tick=now))
    tr.info['arrived']=observation['decision']['admit']
    if tr.info['arrived'] is not True:return 'unadmitted'
    tr.stage=2
    return teach(lambda:tr.sense()[2],tr.step,observation['measurement']['parameters'],variation)


def recheck(folder,row,m,start,count):
    i=start
    def observe():return m['q'][i]
    def write(u):
        nonlocal i
        check(i<start+count and m['stage'][i]==2 and np.array_equal(u,m['targets'][i]),'Teacher drift')
        i+=1
    result=teach(observe,write,load(folder/'admission.json')['measurement']['parameters'],row['variation'])
    check(i==start+count==len(m['targets']),'Teacher record length')
    return result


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
        if status=='training_handoff':status=demonstrate(tr,optical,r['variation'])
    tr.info.update(assistance=int(sum(stage==2 for stage in tr.stages)),source='demonstration_suffix',role=r['role'],place_source=r['teacher'],
                   upstream_only=actor.identity)
    tr.finish(status)
    return status


def worker(layout):
    cv2.setNumThreads(1)
    check(layout in ('IO','OI'),'Wrong rack')
    rows=jobs()
    actor_id=load(AUTH)['actor']
    book=recorder(rows)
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
            print('SIGNED DEMO',layout,i+1,len(todo),flush=True)


def close():
    rows=jobs()
    recorder(rows).finish()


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
          and info['place_source']==row['teacher'] and cmd['goal']==row['goal'] and info['role']=='demo_fit' and info['assistance']==int((m['stage']==2).sum())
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
              and (value['decision']['admit'] is True)==bool(n or info['status']=='instruction_lost'),'Changed handoff')
    if n:
        check(t is not None and recheck(f,row,m,t,n)==info['status'] and len(writes)==t+n,'Teacher mismatch')
    return dict(slot=f.name,group=row['group'],seal=digest(f/'seal.json'),count=n,
                calls=len(log),writes=len(writes),status=info['status'])


def audit():
    rows=jobs()
    book=ledger.authorize(CYCLE,previous())
    cv2.setNumThreads(1)
    records=[]
    with client() as actor,instruments.isolated(motor=load(d.WEIGHTS),
             calibration=load(d.calibrate.RESULT)['radius']) as optical:
        order=rows.copy()
        random.Random(22447).shuffle(order)
        for i,row in enumerate(order):
            records.append(reconstruct(row,actor,optical,book))
            print('VERIFIED',i+1,flush=True)
    publish(RESULT,dict(summary=summary(rows,records),records=records,authority=digest(AUTH),head=book.head,
                       signed=digest(ledger.locked(CYCLE)),role='demo_fit',external=False))


def summary(rows,records):
    roster={r['slot']:r for r in rows}
    check(len(roster)==len(records)==48 and set(roster)=={r['slot'] for r in records},
          'Missing starts')
    result={}
    sufficient=True
    for event in ('instruction_requested','instruction_horizon'):
        sub=[roster[r['slot']] for r in records if r['status']==event]
        result[event]=dict(n=len(sub),parents=len({r['group'] for r in sub}),
                         racks=dict(Counter(r['layout'] for r in sub)))
        v=result[event]
        sufficient&=v['n']>=12 and v['parents']>=3 and len(v['racks'])==2
    return dict(sufficient=sufficient,classes=result,status=dict(Counter(r['status'] for r in records)),
                assigned=len(records),**{k:sum(r[k] for r in records) for k in ('count','calls','writes')})


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='close':close()
    elif sys.argv[1]=='audit':audit()
    else:
        try:worker(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)


if __name__=='__main__':main()
