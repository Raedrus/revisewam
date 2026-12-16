"""Registered M2 joint CARRY perturbations. Practice stops before any PLACE decision."""
from collections import Counter
import os
from pathlib import Path
import random
import shutil
import sys
import time
import traceback

import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v21 import contrast_collect,executor,opening,carry_fit
from training.revision_v21.journal import claim
from training.revision_v21.recovery import host_available
from . import completion_response as last,release_ledger as ledger,parent_space as space
from . import release_rollin as roll,response,reviewer
from .contracts import ROOT,OUT,HERE,DESIGN,PickupV2,load,check,digest,serial,verify,hashes,publish

CYCLE='carry-range-practice'
STORE=OUT/CYCLE
REPORT=ROOT/'reports/revision-v22-carry-range-20261215'
PLAN=ROOT/'plans/revision-v22-carry-range.json'
SCHEDULE=REPORT/'assignments.json'
AUTH=REPORT/'authority.json'
RESULT=REPORT/'result.json'
ARMS=('anchor','pitch','x','both')
GOALS=((12,13),(22,13),(32,13),(32,17))
HISTORY=(last.t.fit.practice.past.SCHEDULE,last.t.fit.practice.SCHEDULE,last.t.SCHEDULE,last.SCHEDULE)


def previous():
    return (*last.history(),last.signed_screen())


def assign(cfg):
    check(cfg['design']==digest(DESIGN) and cfg['role']=='actor_rollin_fit' and
          tuple(cfg['arms'])==ARMS and tuple(map(tuple,cfg['goals']))==GOALS and
          cfg['parents']==6 and cfg['trials']==96 and not any(cfg[k] for k in
          ('external','confirmation','promotion','place','routing','selection')),'Scope changed')
    rng=random.Random(cfg['seed']+1)
    rows=[]
    for i,(jitter,g) in enumerate(space.draw(cfg['seed'],6,HISTORY)):
        rack=('IO','OI')[i%2]
        actions=[(goal,arm) for goal in cfg['goals'] for arm in ARMS]
        rng.shuffle(actions)
        for goal,arm in actions:
            match=digest(serial([CYCLE,g,rack,goal]))
            rows.append(dict(group=g,slot=digest(serial([match,arm])),match=match,arm=arm,
                goal=goal,jitter=jitter,layout=rack,mode='flat2',gap=16,role=cfg['role']))
    check(len({r['slot'] for r in rows})==96 and set(Counter(r['match'] for r in rows).values())=={4},
          'Incomplete factorial')
    return rows


def film(rows):
    return [[next(r['slot'] for r in rows if r['group']==group and r['goal']==list(goal)
            and r['arm']==arm) for arm in ARMS] for rack in ('IO','OI')
            for group in [next(r['group'] for r in rows if r['layout']==rack)] for goal in GOALS]


def perturb(base,arm):
    check(arm in ARMS,'Unknown perturbation')
    if not np.isfinite(base) or abs(base)>12:return None
    x=min(0.,max(-4.5,-11.95-base)) if arm in ('x','both') else 0.
    extra=[float(np.float32(x)),7.5 if arm in ('pitch','both') else 0.]
    check(abs(base+extra[0])<=12 and abs(extra[0])<=10 and abs(extra[1])<=8,'Total authority')
    return extra


def reference(wrist):
    return float(carry_fit.design(wrist)@np.asarray(load(opening.FIT)['delta_mm']['arrival']))


def register():
    rows=assign(load(PLAN))
    check(not any(p.exists() for p in (SCHEDULE,AUTH,STORE,ledger.signed(CYCLE),RESULT)),'Already registered')
    roll.resource_check()
    judge=reviewer.verify_reviewer()
    parent=load(roll.entry.AUTH)['actors']['arrival']
    with response.client() as policy:
        check(policy.identity==parent,'Unexpected actor')
    prior=previous()
    evidence=[last.REPORT/'verification.json',ROOT/'reports/revision-v22-arrival-audit-20261215/verification.json']
    for path in evidence:verify(ROOT,load(path)['artifacts'])
    ledger.allocate(CYCLE,PLAN,rows,parent,prior)
    publish(SCHEDULE,dict(rows=rows,film=film(rows)))
    verify(ROOT,load(response.AUTH)['sources'])
    files=[DESIGN,PLAN,SCHEDULE,*evidence,*HISTORY,ledger.signed(CYCLE),ledger.locked(last.CYCLE),
           roll.entry.AUTH,roll.WEIGHTS,roll.calibrate.RESULT,reviewer.FREEZE,response.AUTH,opening.FIT,
           opening.folder('arrival')/'bundle.json',*roll.instruments.sources(),
           *(ROOT/k for k in load(response.AUTH)['sources']),
           *(HERE/(k+'.py') for k in ('carry_range','tests/test_carry_range','registry','parent_space',
             'release_ledger','release_rollin','completion_response','response_score','clearance_replay')),
           ROOT/'training/revision_v21/instrument.py',ROOT/'training/revision_v2/replay.py']
    publish(AUTH,dict(sources=hashes(files),actor=parent,reviewer=judge,role='actor_rollin_fit',
            created=time.time_ns(),external=False,confirmation=False,routing=False,promotion=False))


def jobs():
    a=load(AUTH)
    verify(ROOT,a['sources'])
    cert=load(ledger.signed(CYCLE))
    rows=assign(load(PLAN))
    check(a['role']=='actor_rollin_fit' and a['actor']==cert['bundle']==load(roll.entry.AUTH)['actors']['arrival']
          and load(SCHEDULE)==dict(rows=rows,film=film(rows)) and
          cert['plan']==digest(PLAN) and cert['rows']==digest(serial(rows)),'Invalid assignment')
    return rows


class Recorder(ledger.Recorder):
    def capture(self,slot,status):
        f=self.store/slot
        start=load(f/'started.json')
        seal=load(f/'seal.json')
        check(seal['started.json']==digest(f/'started.json') and start['slot']==slot and
              load(f/'outcome.json')['status']==status,'Source mismatch')
        src=ledger.Source(slot,'complete' if status=='carry_completed' else 'abort',start['started_ns'],
            time.time_ns(),digest(f/'seal.json'),(seal['start-workspace.png'],),(ledger.sketch(f/'start-workspace.png'),))
        stamp=time.time_ns()
        sig=self.signer.sign(ledger.envelope('source',self.book.plan,self.book.head,stamp,(src,)))
        self.book.ingest(src,stamp,sig)
        record=dict(source=ledger.asdict(src),stamp=stamp,signature=sig.hex())
        publish(self.folder/f'{len(self.records):05d}.json',record)
        self.records.append(record)


def recorder(rows):
    return Recorder(CYCLE,PLAN,rows,load(AUTH)['actor'],STORE,previous())


class Trace(contrast_collect.Trace):
    def step(self,u):
        super().step(u)
        check(np.array_equal(u,self.env.rows[-1]),'Motion readback mismatch')
        self.actual.write(np.asarray(self.env.rows[-1],np.float32).tobytes())

    def boundary(self,name):
        super().boundary(name)
        if name=='arrival':raise response.End('carry_completed')
        if name=='lift' and executor.lift_ok(self.q[-1]):
            base=reference(self.views[1])
            goal=perturb(base,self.condition)
            if goal is None:raise response.End('range_stop')
            self.info.update(base_dx_mm=base,total_dx_mm=base+goal[0],requested_extra=goal)
            self.policy.extra=tuple(goal)


def trial(env,r,policy):
    f=STORE/r['slot']
    claim(f,r,digest(AUTH))
    policy.extra=None
    tr=Trace(response.Logged(env),f,env.prepare(r),'actor')
    tr.condition=r['arm']
    tr.policy=policy
    tr.info.update(role=r['role'])
    with (f/'readback.bin').open('xb',buffering=0) as tr.actual:
        try:status=executor.execute(tr,PickupV2(*r['goal']),policy,'P1')
        except response.End as e:status=str(e)
    check(all(j in (0,1) for j in tr.stages) and len(tr.targets)==len(tr.env.rows),'Extra invocation')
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
    with lease(1),response.client() as policy:
        check(policy.identity==load(AUTH)['actor'],'Actor identity mismatch')
        roll.resource_check()
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,r in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Stop before lease')
            status=trial(env,r,policy)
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
