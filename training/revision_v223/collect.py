"""Blinded, assigned GRASP/CARRY sensor evaluation only. No placement or score sink."""
from pathlib import Path
import os
import random
import shutil
import sys
import time
import traceback
import cv2
import numpy as np
from training.revision_v2 import collect,executor,effects
from training.revision_v21.journal import claim
from training.revision_v21.recovery import host_available
from training.revision_v22 import roles,release_rollin,parent_space
from training.revision_v22.response import Logged
from training.revision_v22.contracts import ROOT,PANEL,PickupV2,check,digest,serial,load,publish,verify,hashes
from training.revision_v221b import screen as before
from . import ledger

CYCLE='v223-exposure'
BASE=ledger.OUT
STORE=BASE/'validation'
HERE=Path(__file__).resolve().parent
PLAN=ROOT/'plans/revision-v223-exposure.json'
REPORT=ledger.REPORT
AUTH=REPORT/'motion-authority.json'
SCHEDULE=REPORT/'assignments.json'


def history():
    return (*before.history(),before.authorized())


def rows():
    c=load(PLAN)
    check(c['cycle']==CYCLE and c['actor']==digest(roles.ACTOR/'bundle.json') and c['role']=='A_valid'
          and c['layout']=='tray' and c['family']=='free' and c['parents']==4 and c['repetitions']==1
          and c['actions']==[[u.x,u.z] for u in PANEL] and c['attempts']==28 and
          not any(c[k] for k in ('external','promotion','confirmation','task_fit')),'Unexpected cohort')
    previous=(*before.prior.last.HISTORY,before.prior.last.SCHEDULE,before.prior.SCHEDULE,before.SCHEDULE)
    points=parent_space.draw(c['seed'],c['parents'],previous)
    old={tuple(r['jitter']) for r in load(roles.ARCHIVE)['rows']}
    rng=random.Random(c['seed']+1)
    result=[]
    for i,(jitter,group) in enumerate(points):
        check(tuple(jitter) not in old,'Reused group')
        actions=list(c['actions'])
        rng.shuffle(actions)
        for goal in actions:
            result.append(dict(group=group,jitter=jitter,draw=i,role='A_valid',goal=goal,
                   slot=digest(serial([CYCLE,group,goal])),mode='free',gap=None,layout='tray'))
    check(len(result)==len({r['slot'] for r in result})==28,'Missing intents')
    return result


def register():
    check(not any(x.exists() for x in (AUTH,SCHEDULE,STORE,ledger.signed(CYCLE),ledger.locked(CYCLE))),
          'Registration already opened')
    bank=rows()
    identity=digest(roles.ACTOR/'bundle.json')
    verify(roles.ACTOR,load(roles.ACTOR/'bundle.json'))
    files=[PLAN,HERE/'collect.py',HERE/'ledger.py',HERE/'tests/test_collect.py',before.SCHEDULE,
       ROOT/'REVISEWAM_2_2_2_PROTOCOL.md',ROOT/'REVISEWAM_2_2_ARCHITECTURE_DESIGN.md',
       ROOT/'reports/revision-v222-20261215/verification.json',roles.ACTOR/'bundle.json',roles.ARCHIVE,
       *(ROOT/'training/revision_v2'/(name+'.py') for name in
         'collect contracts executor effects policy actors features actuator handoff sensors control_data feedback'.split()),
       *(ROOT/'training/revision_v22'/(name+'.py') for name in
         'response parent_space registry release_ledger roles contracts release_rollin'.split()),
       ROOT/'training/revision_v21/journal.py',
       *(ROOT/'sim'/file for file in ('revisewam_v2/preparation.py','revisewam_v2/scene.py',
             'revisewam_v22/readback.py','scene.py','rack_scene.py','cameras.py','wrist_mount.py'))]
    manifest=hashes(files)
    ledger.allocate(CYCLE,PLAN,bank,identity,history())
    publish(SCHEDULE,dict(rows=bank))
    manifest.update(hashes([SCHEDULE,ledger.signed(CYCLE)]))
    publish(AUTH,dict(actor=identity,created=time.time_ns(),sources=manifest,external=False,training=False,
                      placement=False,confirmation=False,routing=False))


def validate():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    planned=load(SCHEDULE)['rows']
    check(planned==rows() and auth['actor']==digest(roles.ACTOR/'bundle.json') and
          not any(auth[k] for k in ('external','training','placement','confirmation','routing')),
          'Changed collection')
    return planned


def recorder(planned):
    return ledger.Recorder(CYCLE,PLAN,planned,load(AUTH)['actor'],STORE,history())


class Trace(collect.Trace):
    def step(self,target):
        check(self.stage in (0,1),'Only upstream commands')
        super().step(target)
        check(np.array_equal(target,self.env.rows[-1]),'Readback drift')
        self.readback.write(np.asarray(self.env.rows[-1],np.float32).tobytes())


def execute(env,folder,row,broker):
    trace=Trace(Logged(env),folder,env.prepare(row),'actor')
    driver=effects.Driver(broker,row,trace)
    check(driver.stop and driver.change is None,'Upstream restriction')
    with (folder/'readback.bin').open('xb',buffering=0) as trace.readback:
        try:status=executor.run_policy(trace,PickupV2(*row['goal']),driver)
        except effects.StopBeforePlace:
            check(trace.info['arrived'] and driver.ticks[2]==0,'Bad handoff interruption')
            status='pickup_only'
    check(len(trace.targets)==len(trace.env.rows) and driver.ticks[2]==0,'Unauthorized motion')
    trace.finish(status)
    return status


def acquire():
    planned=validate()
    book=recorder(planned)
    todo=[r for r in planned if r['slot'] not in book.book.sources]
    if not todo:return
    release_rollin.resource_check()
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with collect.lease(1):
        broker=executor.Broker(roles.ACTOR)
        try:
            check(broker.identity==load(AUTH)['actor'],'Wrong actor')
            from isaaclab.app import AppLauncher
            launcher=AppLauncher(headless=True,enable_cameras=True,
                kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
            from sim.revisewam_v2.preparation import make
            env=make('tray')
            for r in todo:
                check(host_available()>5000 and shutil.disk_usage(BASE).free>15_000_000_000,'Pause before lease')
                folder=STORE/r['slot']
                claim(folder,r,digest(AUTH))
                status=execute(env,folder,r,broker)
                book.capture(folder.name,status)
                print('SIGNED',len(book.records),len(planned),flush=True)
        finally:broker.close()


def close():
    planned=validate()
    if not ledger.locked(CYCLE).exists():recorder(planned).finish()
    book=ledger.authorize(CYCLE,history(),use='screen')
    check(set(book.sources)=={r['slot'] for r in planned},'Incomplete acquisition')
    print('CLOSED',len(book.sources),flush=True)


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
