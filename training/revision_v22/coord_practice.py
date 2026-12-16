"""Fit-only learner roll-ins. A temporarily withheld teaching command is never a learner label."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import time
import sys
import random
import os
import shutil
import traceback
import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import tip_pose,images,pickup_frame
from training.revision_v21 import executor,instrument,opening
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from . import parent_space as space,release_ledger as ledger,termination_inventory as inventory
from . import joint,entry_replay,clearance_replay as prefix,settling_practice as s
from .response import Logged,End
from .contracts import ROOT,HERE,DESIGN,OUT,PickupV2,digest,check,load,publish,verify,hashes,serial

CYCLE='coordination-practice'
PLAN=ROOT/'plans/revision-v22-coordination-practice.json'
REPORT=ROOT/'reports/revision-v22-coordination-20261215'
STORE=OUT/CYCLE
AUTH=REPORT/'practice-authority.json'
SCHEDULE=REPORT/'practice-assignments.json'
RESULT=REPORT/'practice-result.json'
CLOCK={'prompt':0,'delayed':36}
GOALS=((-12,13),(12,13),(12,17),(32,17))


def assign(cfg):
    check(cfg['parents']==4 and cfg['trials']==64 and cfg['role']=='actor_rollin_fit'
          and tuple(cfg['conditions'])==tuple(CLOCK) and cfg['delay']==CLOCK['delayed']
          and cfg['goals']==list(map(list,GOALS)),'Unapproved practice')
    rows=[]
    rng=random.Random(cfg['seed']+1)
    for jitter,g in space.draw(cfg['seed'],4):
        for rack in ('IO','OI'):
            cells=[(list(x),a) for x in GOALS for a in CLOCK]
            rng.shuffle(cells)
            for goal,condition in cells:
                pair=digest(serial([CYCLE,g,rack,goal]))
                rows.append(dict(slot=digest(serial([pair,condition])),pair=pair,group=g,goal=goal,
                    layout=rack,jitter=jitter,arm='both',mode='flat2',gap=16,condition=condition,role=cfg['role']))
    check(len({r['slot'] for r in rows})==64 and set(Counter(r['pair'] for r in rows).values())=={2},
          'Incomplete cells')
    return rows


def register():
    cfg=load(PLAN)
    check(not any(p.exists() for p in (AUTH,SCHEDULE,STORE,RESULT,ledger.signed(CYCLE))) and
          cfg['design']==digest(DESIGN) and not any(cfg[k] for k in
          ('external','promotion','confirmation','review','fit_online')),'Invalid scope')
    source=inventory.evaluate()
    check(source==load(inventory.RESULT) and source['arms']['place-demo']['summary']['opened']['n']==48
          and sum(x['summary']['withheld']['rises'] for x in source['arms'].values())==7,
          'Unverified motivation')
    stamp=inventory.coverage.REPORT
    verify(ROOT,load(stamp/'verification.json')['artifacts'])
    grid=space.lattice(space.old_points())
    check(grid['at_most_one'],'Prior allocation still available')
    rows=assign(cfg)
    s.roll.resource_check()
    with s.training_bank() as (a,_):
        check(a.identity==load(s.AUTH)['actor'],'Changed training bank')
        actor=a.identity
    bundle=digest(serial([actor,digest(PLAN),digest(HERE/'coord_practice.py')]))
    ledger.allocate(CYCLE,PLAN,rows,bundle,space.previous())
    publish(SCHEDULE,dict(rows=rows))
    files=[DESIGN,PLAN,SCHEDULE,ledger.signed(CYCLE),ledger.locked(space.valid.CYCLE),
           stamp/'verification.json',inventory.RESULT,inventory.AUTH,s.AUTH,s.roll.CONTEXT,
           *space.OLD,opening.FIT,s.roll.WEIGHTS,s.roll.calibrate.RESULT,
           HERE/'coord_practice.py',HERE/'tests/test_coord_practice.py',HERE/'parent_space.py',
           HERE/'tests/test_parent_space.py',HERE/'settling_practice.py',HERE/'settling_client.py',
           HERE/'settling_worker.py',HERE/'release_ledger.py',HERE/'registry.py',HERE/'response.py',
           HERE/'joint.py',HERE/'clearance_replay.py',HERE/'entry_replay.py',HERE/'release_rollin.py',
           ROOT/'sim/revisewam_v2/preparation.py',ROOT/'sim/revisewam_v2/scene.py',
           ROOT/'training/revision_v21/executor.py',ROOT/'training/revision_v21/corrections.py',
           *s.roll.motor.runtime_files(),*s.roll.instruments.sources()]
    publish(AUTH,dict(sources=hashes(files),created=time.time_ns(),actor=actor,bundle=bundle,
            role=cfg['role'],assisted=True,old_grid=grid,external=False,review=False,training=False,
            promotion=False,confirmation=False))


def jobs():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    rows=load(SCHEDULE)['rows']
    cert=load(ledger.signed(CYCLE))
    check(auth['role']=='actor_rollin_fit' and auth['assisted'] and auth['actor']==load(s.AUTH)['actor']
          and cert['rows']==digest(serial(rows)) and cert['bundle']==auth['bundle']
          and rows==assign(load(PLAN)) and cert['plan']==digest(PLAN),'Invalid ledger')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['bundle'],STORE,space.previous())


class Opportunity:
    """Training-only intervention. The ordinary instructor keeps checking while delayed."""
    def __init__(self,measurement,delay):
        check(delay in CLOCK.values(),'Invalid delay')
        self.instructor=s.Instructor(measurement)
        self.delay=delay
        self.first=None

    def step(self,q):
        m=self.instructor
        value=m.step(q)
        if value<.0225:return value
        if self.first is None:self.first=m.tick
        if m.tick-self.first<self.delay:
            # Discard the launch decision, retaining the measured pose and
            # stability run. Loss of settlement now cancels a delayed launch.
            m.onset=None
            return .002
        return value


class PairActor(s.Assisted):
    def __init__(self,bank,row):
        check(row['role']=='actor_rollin_fit' and row['condition'] in CLOCK,'Unauthorized assistance')
        super().__init__(bank)
        self.delay=CLOCK[row['condition']]

    def predict(self,p,pix,arm):
        if p.stage==2 and self.teacher is None:self.teacher=Opportunity(self.measurement,self.delay)
        return super().predict(p,pix,arm)


def execute(env,row,f,bank,sensor):
    check(row['condition'] in CLOCK and row['role']=='actor_rollin_fit','Teaching forbidden')
    actors=PairActor(bank,row)
    wrapper=Logged(env)
    tr=joint.JointTrace(wrapper,f,env.prepare(row),'actor')
    tr.actual=(f/'readback.bin').open('xb',buffering=0)
    tr.variant='both'
    tr.instrument=sensor
    tr.carry=actors.transit
    tr.delta=np.asarray(load(opening.FIT)['delta_mm']['arrival'])
    tr.info.update(role=row['role'],carry_variant='both',bundle=actors.identity)
    def admit(w,q):
        check(w is tr.views[1] and np.array_equal(q,tr.q[-1]) and tr.frames[-1]==len(tr.targets)
              and tr.stage==1 and not actors.started,'Noncausal placement')
        value=sensor('arrival',w,tr.views[0],np.stack(tr.q[-5:]))
        publish(f/'admission.json',dict(value,tick=len(tr.targets),issued_ns=time.time_ns()))
        if value['decision']['admit'] is True:
            actors.measurement=value['measurement']['parameters']
            actors.place.features=actors.measurement[:6]
        return value['decision']['admit']
    with patch.object(executor,'arrival',admit):
        try:status=executor.execute(tr,PickupV2(*row['goal']),actors,'P1')
        except End as exc:status=str(exc)
    tr.info.update(source='coordination_jaw',exercise=row['condition'],assistance=len(actors.original),engineered_control=True)
    publish(f/'learner.bin',actors.proposals().tobytes())
    tr.finish(status)
    check(len(wrapper.rows)==len(tr.targets) and (not actors.started or tr.info['arrived'] is True),
          'Readback or eligibility')
    return status


def verify_trial(folder,row,authority,bank,optical):
    actors=PairActor(bank,row)
    check(consumed(folder,row,authority),'No authorized motor start')
    cmd=load(folder/'command.json')
    info=load(folder/'outcome.json')
    m=unpack(folder/'motion.npz')
    crops=unpack(folder/'images.npz')['crops']
    u=prefix.written(folder,m)
    ws,wr=camera(folder/'start-workspace.png'),camera(folder/'start-wrist.png')
    xyz,axis=pickup_frame(ws,wr,m['q'][0])
    check(info['actor']==actors.identity==info['bundle'] and cmd['goal']==row['goal']
          and cmd['source']=='actor' and info['source']=='coordination_jaw' and info['role']==row['role']
          and info['carry_variant']==row['arm']=='both' and info['arm']=='P1'
          and row['condition'] in CLOCK and info['exercise']==row['condition'] and info['engineered_control']
          and np.array_equal(cmd['local']['tab_xyz'],xyz) and np.array_equal(cmd['local']['tab_axis'],axis)
          and np.array_equal(images(ws,wr),crops[0]),'Wrong actor or visual goal')
    actors.transit.extra=entry_replay.motor_goal(folder,m,row,info,optical)
    actors.started=False
    actors.place.features=None
    t=info['boundaries'].get('arrival')
    if t is not None:
        value=optical('arrival',camera(folder/'arrival-wrist.png'),camera(folder/'arrival-workspace.png'),
                      m['q'][t-4:t+1])
        saved=load(folder/'admission.json')
        check(saved['tick']==t and all(value[k]==saved[k] for k in ('decision','measurement'))
              and value['decision']['admit'] is info['arrived'],'Changed admission')
        if info['arrived'] is True:
            actors.measurement=value['measurement']['parameters']
            actors.place.features=value['measurement']['parameters'][:6]
    log=np.fromfile(folder/'motor.bin',executor.LOG)
    current=None
    for (p,pix,applied),r in zip(instrument.packets(folder,m,info,cmd,crops),log,strict=True):
        if p.stage!=current:
            check((current,p.stage) in ((None,0),(0,1),(1,2)),'Unassigned invocation')
            if p.stage==2:check(p.tick==t and info['arrived'] is True,'Invalid PLACE')
            current=p.stage
            count=0
        raw,key=actors.predict(p,pix,'P1')
        check(key==r['sha'].tobytes().hex() and np.array_equal(raw,r['raw'])
              and p.stage==r['stage'],'Changed policy output')
        target,code,why,count,override=executor.guarded(p.q[-1],raw,p.stage,'P1',count)
        check(not override and not r['override'] and why==r['reason'] and np.array_equal(target,r['target'])
              and applied==(code!=2 and count<5) and (not applied or np.array_equal(target,u[p.tick])),
              'Veto, event or write mismatch')
    hold=int((m['stage']==3).sum())
    check((info['status']=='withdrawn' and hold==45 and np.all(u[-45:]==u[-46]))
          or (info['status']!='withdrawn' and hold==0),'Invalid hold')
    proposal=actors.proposals()
    check(len(proposal)==info['assistance'] and proposal.tobytes()==(folder/'learner.bin').read_bytes(),
          'Learner proposal mismatch')
    place=int((m['stage']==2).sum())
    check(len(proposal) in (place,place+1),'Missing instructor')

    return dict(slot=folder.name,seal=digest(folder/'seal.json'),calls=len(log),written=len(u),
            status=info['status'],place=place,assisted=len(proposal),hold=hold)


def worker(layout):
    check(layout in ('IO','OI'),'Unknown rack')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),s.training_bank() as (actors,sensor):
        check(actors.identity==load(AUTH)['actor'],'Changed policy')
        s.roll.resource_check()
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
                    kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,row in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Pause before lease')
            folder=STORE/row['slot']
            claim(folder,row,digest(AUTH))
            status=execute(env,row,folder,actors,sensor)
            book.capture(folder.name,status)
            print('SIGNED',layout,i+1,len(todo),flush=True)


def first(mask):
    where=np.flatnonzero(mask)
    return int(where[0]) if len(where) else None


def excursion(height,gap,start,request):
    if start is None:return None
    end=len(gap) if request is None else request+1
    check(0<=start<end<=len(gap)==len(height),'Bad window')
    held=(gap[start:end]>=16.)&(gap[start:end]<35.)
    above=height[start:end]-height[start]>=2.
    idx=first(held.cumprod().astype(bool)&above)
    return None if idx is None else start+idx


def describe(row,record):
    f=STORE/row['slot']
    m=unpack(f/'motion.npz')
    ids=np.flatnonzero(m['stage']==2)
    check(len(ids)==record['place'],'Missing invocation')
    result=dict(record,group=row['group'],rack=row['layout'],condition=row['condition'],pair=row['pair'],
                goal=row['goal'],opportunity=None,request=None,proposed=None,opened=None,upward=None,
                lost=None,closed_finish=False)
    if not len(ids):return result
    check((np.diff(ids)==1).all(),'Invocation gap')
    q=m['q'][ids[0]:ids[-1]+2]
    command=m['targets'][ids,7:]
    actor=np.fromfile(f/'learner.bin','<f4').reshape(-1,executor.FLOATS)[:len(ids)]
    raw=np.fromfile(f/'motor.bin',executor.LOG)[ids]['raw']
    check(np.array_equal(actor[:,:7],raw[:,:7]) and np.array_equal(actor[:,8:],raw[:,8:]),
          'Arm or event intervention')
    observer=Opportunity(load(f/'admission.json')['measurement']['parameters'],CLOCK[row['condition']])
    expected=np.array([observer.step(v) for v in q[:-1]],dtype=np.float32)
    check(np.array_equal(np.repeat(expected[:,None],2,1),command),'Incorrect assistance')
    gap=q[:,7:].sum(1,dtype=np.float64)*1000.
    height=np.array([tip_pose(xx)[0][2] for xx in q])*1000
    begin=observer.first
    request=first(command[:,0]>=.0225)
    check(request is None or (begin is not None and request>=begin+CLOCK[row['condition']]),
          'Released before permit')
    after=None if request is None else first((np.arange(len(q))>request)&(gap>=45.))
    result.update(opportunity=begin,request=request,proposed=first(actor[:,7]>=.0225),opened=after,
        upward=excursion(height,gap,begin,request),lost=observer.instructor.lost,
        closed_finish=bool(record['status']=='withdrawn' and gap[-1]<45. and after is None),
        end_gap=float(gap[-1]),rise_mm=float(height[-1]-min(height)))
    return result


def summary(records):
    check(len({r['slot'] for r in records})==len(records)==64,'Incomplete practice')
    pairs={}
    for r in records:
        group=pairs.setdefault(r['pair'],{})
        check(r['condition'] in CLOCK and r['condition'] not in group,'Repeated condition')
        group[r['condition']]=r
    check(len(pairs)==32 and len({r['group'] for r in records})==4,'Lost parent')
    common=[]
    events=[]
    for pair in pairs.values():
        a,b=[pair[k] for k in CLOCK]
        check(all(a[k]==b[k] for k in ('rack','goal','group')),'Wrong sibling')
        if a['opened'] is not None and b['opportunity'] is not None:
            common.append(b)
            if b['upward'] is not None and a['proposed'] is not None and b['proposed'] is not None:
                events.append(b)
    def counts(sample):
        return dict(n=len(sample),parents=len({x['group'] for x in sample}),
                    racks=dict(Counter(x['rack'] for x in sample)))
    arms={}
    for arm in CLOCK:
        rows=[x for x in records if x['condition']==arm]
        arms[arm]=dict(status=dict(Counter(x['status'] for x in rows)),entered=sum(bool(x['place']) for x in rows),
            closed_finish=sum(x['closed_finish'] for x in rows),
            **{k:sum(x[k] is not None for x in rows) for k in
               ('opportunity','request','proposed','opened','upward','lost')})
    positive=counts(events)
    return dict(assigned=len(records),arms=arms,opportunities=counts(common),excursions=positive,
            eligible=bool(len(common)>=12 and len(events)>=6 and positive['parents']>=3 and
                          set(positive['racks'])=={'IO','OI'}),
            **{k:sum(x[k] for x in records) for k in ('written','assisted','place','hold','calls')})


def audit():
    cv2.setNumThreads(1)
    rows=jobs()
    book=ledger.authorize(CYCLE,space.previous())
    random.Random(22962).shuffle(rows)
    records=[]
    with s.training_bank() as (actor,optical):
        check(actor.identity==load(AUTH)['actor'],'Different bank')
        for i,row in enumerate(rows):
            f=STORE/row['slot']
            check(book.sources[f.name].payload==digest(f/'seal.json'),'Different seal')
            actual=verify_trial(f,row,digest(AUTH),actor,optical)
            records.append(describe(row,actual))
            print('REPLAY',i+1,flush=True)
    publish(RESULT,dict(summary=summary(records),records=records,authority=digest(AUTH),head=book.head,
                       assisted=True,training=False,external=False,promotion=False,confirmation=False))


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='close':recorder(jobs()).finish()
    elif op=='audit':audit()
    else:
        try:worker(op)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)


if __name__=='__main__':main()
