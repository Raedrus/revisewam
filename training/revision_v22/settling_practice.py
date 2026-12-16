"""Signed assisted learner-state data, separate from every evaluation and policy process."""
from collections import Counter
from contextlib import contextmanager,ExitStack
from tempfile import TemporaryDirectory
from .settling_client import AssistedClient
from pathlib import Path
from unittest.mock import patch
import os
import random
import shutil
import sys
import time
import traceback
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from training.revision_v2.collect import lease
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import tip_pose,finger_gap_m,pickup_frame,images
from training.revision_v21 import executor,opening,instrument
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from . import opening_practice as old,release_ledger as ledger,release_rollin as roll,joint
from . import entry_replay,clearance_replay as prefix,clearance_teacher as teacher
from .response import Logged,End
from .release_queries import queries
from .contracts import ROOT,HERE,DESIGN,PANEL,OUT,PickupV2,check,serial,load,digest,verify,hashes,publish

CYCLE='settling-practice'
REPORT=old.REPORT
PLAN=ROOT/'plans/revision-v22-settling-practice.json'
STORE=OUT/'stability'/CYCLE
AUTH=REPORT/'settling-authority.json'
SCHEDULE=REPORT/'settling-assignments.json'
REPLAY=REPORT/'settling-replay.json'


@contextmanager
def training_bank():
    with ExitStack() as stack:
        transit=stack.enter_context(roll.client())
        check(transit.identity==load(roll.entry.AUTH)['actors']['arrival'],'Upstream drift')
        area=Path(stack.enter_context(TemporaryDirectory(prefix='settling-practice-')))
        place=AssistedClient(area,*old.components())
        stack.callback(place.close)
        sensor=stack.enter_context(roll.instruments.isolated(motor=load(roll.WEIGHTS),
                                   calibration=load(roll.calibrate.RESULT)['radius']))
        yield joint.Actors(transit,place),sensor


def prior():
    books=old.prior()
    return (*books,ledger.authorize(old.CYCLE,books))


def assign(cfg):
    check(cfg['parents']==4 and cfg['role']=='actor_rollin_fit' and cfg['trials']==56,'Invalid allocation')
    earlier=(roll.SCHEDULE,old.valid.SCHEDULE,old.q.SCHEDULE,old.paired.SCHEDULE,old.SCHEDULE)
    rows=[]
    rng=random.Random(cfg['seed']+1)
    for jitter,g in roll.new_groups(cfg['seed'],cfg['parents'],earlier):
        for rack in ('IO','OI'):
            goals=[[v.x,v.z] for v in PANEL]
            rng.shuffle(goals)
            for goal in goals:
                rows.append(dict(group=g,slot=digest(serial([CYCLE,g,goal,rack])),role=cfg['role'],
                       goal=goal,layout=rack,jitter=jitter,mode='flat2',gap=16,arm='both',
                       intervention='training_jaw'))
    check(len({r['slot'] for r in rows})==cfg['trials'],'Missing trial')
    return rows


def timing_trigger():
    from . import jaw_projection as proj
    import torch
    report=load(proj.RESULT)
    check(not report['development'] and proj.evaluate()==report,'Source not reproduced')
    j=proj.j
    x=torch.load(j.STORE/'practice.pt',weights_only=True,map_location='cpu')
    z=j.logits(x['features'],j.readout(j.diagnosis.load_models()[0]).cpu())
    request=(j.jaw(z).mean(-1)>=.0225)&x['active']
    labels=(x['truth']>=.0225)&x['valid']
    check(request.any(1).all() and labels.any(1).all(),'Missing reference')
    delay=labels.float().argmax(1)-request.float().argmax(1)
    check(int((delay>0).sum())*3>=len(delay),'Weak timing evidence')
    return dict(assigned=len(x['active']),difference={str(int(k)):int((delay==k).sum())
                for k in torch.unique(delay)},after_request=int((delay>0).sum()))


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and not STORE.exists() and not AUTH.exists()
          and not any(cfg[k] for k in ('external','review','promotion','confirmation','fit_online')),
          'Invalid study')
    old.jobs()
    timing=timing_trigger()
    with training_bank() as (bank,_):actor=bank.identity
    bundle=digest(serial([actor,digest(PLAN),digest(HERE/'settling_practice.py')]))
    rows=assign(cfg)
    ledger.allocate(CYCLE,PLAN,rows,bundle,prior())
    publish(SCHEDULE,dict(rows=rows))
    files=[PLAN,DESIGN,SCHEDULE,ledger.signed(CYCLE),ledger.locked(old.CYCLE),old.AUTH,old.REPLAY,
           REPORT/'projection.json',REPORT/'projection-authority.json',HERE/'settling_practice.py',
           HERE/'tests/test_settling_practice.py',HERE/'release_queries.py',HERE/'clearance_teacher.py',
           HERE/'settling_worker.py',HERE/'settling_client.py',HERE/'joint.py',HERE/'response.py',HERE/'clearance_replay.py',HERE/'entry_replay.py',
           ROOT/'training/revision_v21/executor.py',ROOT/'training/revision_v21/events.py']
    publish(AUTH,dict(sources=hashes(files),actor=actor,bundle=bundle,timing=timing,created=time.time_ns(),
                      role=cfg['role'],assisted=True,external=False,review=False,promotion=False,confirmation=False))


def jobs():
    old.jobs()
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    rows=load(SCHEDULE)['rows']
    check(rows==assign(load(PLAN)) and auth['assisted'] and auth['role']=='actor_rollin_fit' and
          auth['actor']!=load(old.AUTH)['actor'] and load(ledger.signed(CYCLE))['rows']==digest(serial(rows)),
          'Wrong training use')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['bundle'],STORE,prior())


class Instructor:
    """Only the optical reading and measured current arm/finger values enter the instructor."""
    def __init__(self,measurement):
        self.point,self.R=teacher.align(measurement,'yaw')
        self.last=None
        self.stable=0
        self.onset=self.lost=None
        self.tick=-1

    def step(self,q):
        self.tick+=1
        if self.onset is not None:return .04
        gap=finger_gap_m(q)
        if self.lost is None and not .016<=gap<.035:self.lost=self.tick
        if self.tick<30 or self.lost is not None:return .002
        pos,B,_=tip_pose(q)
        good=(self.last is not None and np.linalg.norm(pos-self.last)<.0002 and
              np.linalg.norm(pos[:2]-self.point[:2])<=.0015 and abs(pos[2]-self.point[2])<=.0015
              and Rotation.from_matrix(B@self.R.T).magnitude()<.018)
        self.stable=self.stable+1 if good else 0
        self.last=pos
        if self.stable>=6:
            self.onset=self.tick
            return .04
        return .002


class Assisted(joint.Actors):
    """Training broker. Originals are logged separately from combined training actions."""
    def __init__(self,bank):
        super().__init__(bank.transit,bank.place)
        self.place.features=None
        self.transit.extra=None
        self.measurement=None
        self.teacher=None
        self.original=[]

    def predict(self,p,pix,arm):
        raw,key=super().predict(p,pix,arm)
        if p.stage==2:
            if self.teacher is None:self.teacher=Instructor(self.measurement)
            self.original.append(raw.copy())
            raw=raw.copy()
            raw[7]=self.teacher.step(p.q[-1])
            self.place.acknowledge(raw[7])
        return raw,key

    def proposals(self):
        return np.asarray(self.original,dtype='<f4').reshape(-1,executor.FLOATS)


def execute(env,row,f,bank,sensor):
    check(row['intervention']=='training_jaw' and row['role']=='actor_rollin_fit','Teaching forbidden')
    actors=Assisted(bank)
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
    tr.info.update(source='training_jaw',assistance=len(actors.original),engineered_control=True)
    publish(f/'learner.bin',actors.proposals().tobytes())
    tr.finish(status)
    check(len(wrapper.rows)==len(tr.targets) and (not actors.started or tr.info['arrived'] is True),
          'Readback or eligibility')
    return status


def verify_trial(folder,row,authority,bank,optical):
    actors=Assisted(bank)
    check(consumed(folder,row,authority),'No authorized motor start')
    cmd=load(folder/'command.json')
    info=load(folder/'outcome.json')
    m=unpack(folder/'motion.npz')
    crops=unpack(folder/'images.npz')['crops']
    u=prefix.written(folder,m)
    ws,wr=camera(folder/'start-workspace.png'),camera(folder/'start-wrist.png')
    xyz,axis=pickup_frame(ws,wr,m['q'][0])
    check(info['actor']==actors.identity==info['bundle'] and cmd['goal']==row['goal']
          and cmd['source']=='actor' and info['source']=='training_jaw' and info['role']==row['role']
          and info['carry_variant']==row['arm']=='both' and info['arm']=='P1'
          and row['intervention']=='training_jaw' and info['engineered_control']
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
    onset=first=lost=None
    if place:
        y=queries(m['q'][t:t+place+1],u[t:t+place],actors.measurement,'yaw')
        labels=y['mask'][:,0]
        check(np.array_equal(y['chunk'][labels,0,7],u[t:t+place,7][labels]),'Inconsistent teacher')
        def first_true(seq):
            hits=np.flatnonzero(seq)
            return int(hits[0]) if len(hits) else None
        onset=first_true(u[t:t+place,7]>=.0225)
        first=first_true(proposal[:place,7]>=.0225)
        lost=actors.teacher.lost
        check(onset is None or (onset==actors.teacher.onset and lost is None and
              y['phase'][onset]==1 and labels[onset]),'Request without independent support')
    return dict(slot=folder.name,seal=digest(folder/'seal.json'),calls=len(log),written=len(u),
                status=info['status'],group=row['group'],rack=row['layout'],place=place,
                assisted=len(proposal),onset=onset,learner=first,lost=lost,hold=hold)


def summarize(records):
    check(len(records)==len({r['slot'] for r in records})==56 and
          len({r['group'] for r in records})==4,'Incomplete coverage')
    opens=[r for r in records if r['onset'] is not None]
    delays=[r for r in opens if r['learner'] is not None and r['learner']<r['onset']]
    groups=Counter(r['group'] for r in opens)
    racks=Counter(r['rack'] for r in opens)
    n=len(opens)
    eligible=bool(n>=24 and len(groups)==4 and min(groups.values())>=4 and
                  len(racks)==2 and min(racks.values())>=8 and len(delays)>=6 and
                  len({r['group'] for r in delays})>=2)
    return dict(eligible_for_timing_study=eligible,assigned=len(records),openings=n,
            by_parent=dict(groups),by_rack=dict(racks),earlier_learner=len(delays),
            simultaneous=sum(r['learner']==r['onset'] for r in opens),
            later_or_no_learner=sum(r['learner'] is None or r['learner']>r['onset'] for r in opens),
            lost=sum(r['lost'] is not None for r in records),status=dict(Counter(r['status'] for r in records)),
            **{k:sum(r[k] for r in records) for k in ('calls','assisted','written','place','hold')})


def worker(layout):
    check(layout in ('IO','OI'),'Invalid layout')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),training_bank() as (actors,sensor):
        check(actors.identity==load(AUTH)['actor'],'Unverified policy')
        roll.resource_check()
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
            book.capture(f.name,status)
            print('SIGNED',layout,i+1,len(todo),flush=True)


def audit():
    cv2.setNumThreads(1)
    rows=jobs()
    book=ledger.authorize(CYCLE,prior())
    random.Random(22073).shuffle(rows)
    records=[]
    with training_bank() as (actors,sensor):
        check(actors.identity==load(AUTH)['actor'],'Unverified policy')
        for i,r in enumerate(rows):
            f=STORE/r['slot']
            check(book.sources[f.name].payload==digest(f/'seal.json'),'Different execution')
            records.append(verify_trial(f,r,digest(AUTH),actors,sensor))
            print('VERIFIED',i+1,flush=True)
    publish(REPLAY,dict(summary=summarize(records),assisted=True,records=records,assigned=len(rows),authority=digest(AUTH),
                        head=book.head,training=False,external=False,promotion=False))


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='close':recorder(jobs()).finish()
    elif sys.argv[1]=='audit':audit()
    else:
        try:worker(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)


if __name__=='__main__':main()
