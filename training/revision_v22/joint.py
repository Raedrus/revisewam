"""Fresh M2 joint-skill assessment in the supported family only, with assigned skill order."""
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter
from contextlib import ExitStack,contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v2.contracts import PickupV2
from training.revision_v2.replay import camera
from training.revision_v21 import executor,opening,contrast_collect
from training.revision_v21.journal import claim,consumed
from training.revision_v21.invocation import START,CONTINUE
from training.revision_v21.route_actor import RoutedActor
from training.revision_v21.recovery import host_available
from .contracts import ROOT,HERE,DESIGN,PANEL,OUT,REPORT,check,serial,load,digest,hashes,verify,publish
from . import calibrate,entry,entry_audit,entry_replay,instruments,reviewer
from .fit_identified import WEIGHTS
from .response import End,Logged
from .carry_client import client

PLAN=ROOT/'plans/revision-v22-supported-motor.json'
SCHEDULE=REPORT/'supported-motor-assignments.json'
AUTH=REPORT/'supported-motor-authority.json'
STORE=OUT/'supported-motor'
AUDIT=OUT/'scoring-only'/'supported-motor'
BLIND=STORE/'blind'
SLOTS=STORE/'slots'


def eligible():
    result=load(entry_audit.RESULT)
    check(result['assigned']==592 and result['verification']==digest(entry_audit.REF) and
          load(entry_audit.REF)['lock']==digest(entry_audit.PRED) and
          load(entry_audit.PRED)['authority']==digest(entry.AUTH) and
          load(entry_replay.RESULT)['assigned']==592,'Missing independent M2 screen')
    s=result['stats']['flat2']
    check(all(s['checks'].values()) and s['stress']['partial']['informative'] and
          all(s['normal'][k]['both']['partial']['eligible'] for k in ('anchor','both'))
          and result['stats']['free']['checks']['protected'],'Supported branch failed')
    return s['checks']


def allocate(cfg):
    check(cfg['parents']==6 and cfg['trials']==168 and cfg['arms']==['anchor','both']
          and cfg['role']=='actor_qualify','Changed assessment')
    prior=calibrate.previous()
    for path in (calibrate.LEDGER,entry.SCHEDULE):
        prior.update(tuple(r['jitter']) for r in load(path)['rows'])
    rng=random.Random(cfg['seed'])
    rows=[]
    for i in range(6):
        jitter=[round(rng.uniform(-m,m),4) for m in (2,3,4)]
        check(tuple(jitter) not in prior,'Old group')
        prior.add(tuple(jitter))
        group=digest(serial(['joint22',jitter]))
        for layout in ('IO','OI'):
            jobs=[(arm,[g.x,g.z]) for arm in cfg['arms'] for g in PANEL]
            rng.shuffle(jobs)
            for arm,goal in jobs:
                k=digest(serial([group,layout,goal]))
                rows.append(dict(slot=digest(serial([k,arm])),role='actor_qualify',group=group,
                   jitter=jitter,layout=layout,mode='flat2',gap=16,match=k,arm=arm,goal=goal))
    check(len(rows)==len({r['slot'] for r in rows})==168 and
          set(Counter(r['match'] for r in rows).values())=={2},'Lost pairing')
    return rows


class Actors:
    """CarryClient cannot issue PLACE. P1 has no access to earlier commands or decisions."""
    def __init__(self,transit,place):
        self.transit=transit
        self.place=place
        self.identity=digest(serial([transit.identity,place.identity,'P1']))
        self.started=False

    def predict(self,p,pixel,arm):
        check(arm=='P1','Changed PLACE policy')
        if p.stage!=2:
            check(not self.started and p.stage in (0,1),'Illegal return')
            return self.transit.predict(p,pixel,arm)
        raw,key=self.place.predict(p,pixel,CONTINUE if self.started else START)
        self.started=True
        result=np.zeros(executor.FLOATS,np.float32)
        result[:280]=raw[:280]
        result[-1]=raw[-1]
        return result,key


@contextmanager
def workers():
    with ExitStack() as stack:
        transit=stack.enter_context(client())
        d=stack.enter_context(TemporaryDirectory(prefix='joint22-'))
        place=RoutedActor(Path(d))
        stack.callback(place.close)
        optical=stack.enter_context(instruments.isolated(motor=load(WEIGHTS),
                                            calibration=load(calibrate.RESULT)['radius']))
        judge=stack.enter_context(reviewer.clean())
        yield Actors(transit,place),optical,judge


class JointTrace(entry.EntryTrace):
    def boundary(self,name):
        if name=='arrival':
            contrast_collect.Trace.boundary(self,name)
        else:
            super().boundary(name)

    def step(self,u):
        super().step(u)
        check(np.array_equal(u,self.env.rows[-1]),'Motion readback mismatch')
        self.actual.write(np.asarray(self.env.rows[-1],np.float32).tobytes())

    def finish(self,status):
        super().finish(status)
        self.actual.close()


def trial(env,r,actors,optical,judge,key):
    f=SLOTS/r['slot']
    claim(f,r,key)
    wrapper=Logged(env)
    tr=JointTrace(wrapper,f,env.prepare(r),'actor')
    tr.actual=(f/'readback.bin').open('xb',buffering=0)
    tr.variant=r['arm']
    tr.instrument=optical
    tr.carry=actors.transit
    tr.carry.extra=None
    actors.started=False
    tr.delta=np.asarray(load(opening.FIT)['delta_mm']['arrival'])
    tr.info.update(role=r['role'],carry_variant=r['arm'],bundle=actors.identity)
    def admit(w,q):
        check(w is tr.views[1] and np.array_equal(q,tr.q[-1]) and tr.frames[-1]==len(tr.targets)
              and tr.stage==1 and not actors.started,'Noncausal placement')
        value=optical('arrival',w,tr.views[0],np.stack(tr.q[-5:]))
        publish(f/'admission.json',dict(value,tick=len(tr.targets),issued_ns=time.time_ns()))
        return value['decision']['admit']
    with patch.object(executor,'arrival',admit):
        try:
            status=executor.execute(tr,PickupV2(*r['goal']),actors,'P1')
        except End as exc:
            status=str(exc)
    tr.finish(status)
    check(len(wrapper.rows)==len(tr.targets) and (not actors.started or tr.info['arrived'] is True),
          'Missing readback or admission')
    note=dict(slot=f.name,seal=digest(f/'seal.json'),answer='u',packet=None,
              instrument=load(AUTH)['reviewer'],status=status)
    if status=='withdrawn':
        views=np.stack([camera(f/(t+'-'+k+'.png')) for t in ('start','settled')
                       for k in ('comparison','workspace')])
        answer=judge(views)
        check(answer.instrument==note['instrument'],'Reviewer drift')
        note.update(answer=answer.answer,packet=answer.pixels)
    lock=BLIND/(f.name+'.json')
    publish(lock,dict(note,locked_ns=time.time_ns()))
    if status=='withdrawn':
        # One-way sink after RGB lock. No score is computed or returned here.
        publish(AUDIT/lock.name,dict(env.audit_only(),seal=note['seal'],blind=digest(lock)))
    return status


def verify_plan():
    ctx=load(AUTH)
    verify(ROOT,ctx['sources'])
    check(not ctx['training'] and not ctx['confirmation'] and not ctx['promotion'] and
          ctx['scope']=='flat2' and load(SCHEDULE)['rows']==allocate(load(PLAN)),'Unauthorized launch')
    eligible()
    entry.verified()
    return ctx,load(SCHEDULE)['rows']


def worker(layout):
    check(layout in ('IO','OI'),'No other family')
    ctx,rows=verify_plan()
    key=digest(AUTH)
    tasks=[]
    for r in rows:
        if r['layout']!=layout:continue
        f=SLOTS/r['slot']
        if not f.exists():tasks.append(r)
        else:check(consumed(f,r,key) and (BLIND/(f.name+'.json')).is_file(),'Incomplete lease')
    if not tasks:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),workers() as bank:
        check(bank[0].identity==ctx['actor'] and reviewer.verify_reviewer()==ctx['reviewer'],'Changed models')
        free=int(subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free',
            '--format=csv,noheader,nounits'],text=True).strip())
        check(host_available()>=14000 and free>=12000 and shutil.disk_usage(OUT).free>24_000_000_000,
              'Host, GPU or disk below launch reserve')
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,r in enumerate(tasks):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Resource floor')
            start=time.monotonic()
            status=trial(env,r,*bank,key)
            print('CLOSED',layout,i+1,len(tasks),r['slot'][:12],status,round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    try:
        worker(sys.argv[1])
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)
