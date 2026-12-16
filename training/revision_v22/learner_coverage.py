"""Final bounded M2 practice inventory. No predictor updates, selection or task grades."""
from collections import Counter
from pathlib import Path
import random
import os
import sys
import shutil
import time
import traceback
import numpy as np
import cv2
from training.revision_v2.collect import lease
from training.revision_v2.replay import unpack
from training.revision_v21.journal import claim
from training.revision_v21.recovery import host_available
from . import settling_practice as s,approach_practice as demo,release_ledger as ledger
from . import command_reference as command,negative_support as study
from .contracts import ROOT,HERE,DESIGN,PANEL,OUT,digest,load,serial,verify,check,publish,hashes

CYCLE='learner-coverage'
PLAN=ROOT/'plans/revision-v22-learner-coverage.json'
STORE=OUT/CYCLE
REPORT=ROOT/'reports/revision-v22-coverage-20261215'
AUTH=REPORT/'authority.json'
SCHEDULE=REPORT/'assignments.json'
RESULT=REPORT/'support.json'


def previous():
    prior=demo.previous()
    return (*prior,ledger.authorize(demo.CYCLE,prior))


def assign(cfg):
    check(cfg['role']=='actor_rollin_fit' and cfg['parents']==8 and cfg['trials']==112,'Practice only')
    earlier=(s.roll.SCHEDULE,s.old.valid.SCHEDULE,s.old.q.SCHEDULE,s.old.paired.SCHEDULE,
             s.old.SCHEDULE,s.SCHEDULE,demo.test.SCHEDULE,demo.SCHEDULE)
    jobs=[]
    rng=random.Random(cfg['seed']+1)
    for jitter,group in s.roll.new_groups(cfg['seed'],cfg['parents'],earlier):
        for layout in ('IO','OI'):
            goals=[[v.x,v.z] for v in PANEL]
            rng.shuffle(goals)
            for goal in goals:
                jobs.append(dict(slot=digest(serial([CYCLE,group,layout,goal])),group=group,
                    jitter=jitter,layout=layout,mode='flat2',gap=16,role=cfg['role'],goal=goal,
                    arm='both',intervention='training_jaw'))
    check(len({r['slot'] for r in jobs})==cfg['trials'],'Duplicate assignment')
    return jobs


def register():
    cfg=load(PLAN)
    demo.jobs()
    check(not AUTH.exists() and not STORE.exists() and cfg['design']==digest(DESIGN)
          and not any(cfg[k] for k in ('external','training','review','selection','promotion','confirmation')),
          'Ineligible scope')
    source=load(study.RESULT)
    verify(ROOT,load(study.AUTH)['sources'])
    check(source['authority']==digest(study.AUTH) and source['summary']==study.describe(
          source['learner'],source['demo'],source['earlier']) and
          not source['summary']['decision']['representation_study'],'No motivation')
    rows=assign(cfg)
    identity=load(s.AUTH)['actor']
    ledger.allocate(CYCLE,PLAN,rows,identity,previous())
    publish(SCHEDULE,dict(rows=rows))
    files=[PLAN,DESIGN,SCHEDULE,ledger.signed(CYCLE),ledger.locked(demo.CYCLE),
           study.RESULT,study.AUTH,command.RESULT,s.AUTH,demo.AUTH,study.observer.REPORT/'verification.json',
           HERE/'learner_coverage.py',HERE/'tests/test_learner_coverage.py',HERE/'settling_practice.py',
           HERE/'release_ledger.py',HERE/'command_reference.py',HERE/'onset_observer.py']
    publish(AUTH,dict(sources=hashes(files),actor=identity,created=time.time_ns(),
              role=cfg['role'],training=False,external=False,review=False,selection=False,promotion=False,
              confirmation=False,assisted=True))


def jobs():
    demo.jobs()
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    rows=load(SCHEDULE)['rows']
    check(rows==assign(load(PLAN)) and digest(serial(rows))==load(ledger.signed(CYCLE))['rows'] and
          auth['actor']==load(s.AUTH)['actor'] and auth['assisted'] and
          auth['role']=='actor_rollin_fit','Changed cohort')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['actor'],STORE,previous())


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
            status=s.execute(env,row,folder,actors,sensor)
            book.capture(folder.name,status)
            print('SIGNED',layout,i+1,len(todo),flush=True)


def complete(r):
    return (r['place']>0 and r['onset'] is None and r['lost'] is None and
            r['status'] in ('withdrawn','timeout_withdrawal'))


def summarize(records):
    check(len(records)==len({r['slot'] for r in records})==112 and
          len({r['group'] for r in records})==8,'Missing start')
    def counts(sub):
        return dict(n=len(sub),parents=len({r['group'] for r in sub}),
                   racks=dict(Counter(r['rack'] for r in sub)),by_parent=dict(Counter(r['group'] for r in sub)))
    positive=counts([r for r in records if r['onset'] is not None])
    negative=[r for r in records if complete(r)]
    near=counts([r for r in negative if r['minimum_mm']<=1.5])
    supported=bool(positive['n']>=32 and positive['parents']>=4 and len(positive['racks'])==2
             and near['n']>=4 and near['parents']>=3 and len(near['racks'])==2)
    return dict(assigned=len(records),openings=positive,non_openings=counts(negative),near=near,
             no_entry=sum(not r['place'] for r in records),
             censored=sum(r['place']>0 and r['onset'] is None and not complete(r) for r in records),
             status=dict(Counter(r['status'] for r in records)),sufficient=supported,
             **{k:sum(r[k] for r in records) for k in ('calls','assisted','written','place','hold')})


def distance(f):
    m=unpack(f/'motion.npz')
    ids=np.flatnonzero(m['stage']==2)
    x=command.observed(f,ids,m,load(command.RESULT)['reference'])
    return float(np.sinh(x[:,1].astype(np.float64)).min())


def audit():
    cv2.setNumThreads(1)
    rows=jobs()
    book=ledger.authorize(CYCLE,previous())
    random.Random(22742).shuffle(rows)
    records=[]
    with s.training_bank() as (actors,sensor):
        check(actors.identity==load(AUTH)['actor'],'Different bank')
        for i,r in enumerate(rows):
            f=STORE/r['slot']
            check(book.sources[f.name].payload==digest(f/'seal.json'),'Different archive')
            item=s.verify_trial(f,r,digest(AUTH),actors,sensor)
            records.append(dict(item,minimum_mm=distance(f) if complete(item) else None))
            print('VERIFIED',i+1,flush=True)
    publish(RESULT,dict(summary=summarize(records),records=records,authority=digest(AUTH),head=book.head,
              assisted=True,training=False,external=False,promotion=False,confirmation=False,selection=False))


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
