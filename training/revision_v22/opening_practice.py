"""M2 signed practice with the selected P1. No grade, teacher or controller edits."""
from pathlib import Path
import random
import os
import shutil
import sys
import time
import traceback
import cv2
from training.revision_v2.collect import lease
from training.revision_v21.journal import claim
from training.revision_v21.recovery import host_available
from . import release_rollin as roll,release_replay as replay,release_ledger as ledger
from . import release_valid as valid,release_qualify as q,shared_prefix as paired,hold_stability as study
from .contracts import ROOT,HERE,DESIGN,PANEL,OUT,check,serial,load,digest,verify,hashes,publish

REPORT=study.REPORT
CYCLE='opening-practice'
PLAN=ROOT/'plans/revision-v22-opening-practice.json'
STORE=OUT/'stability'/CYCLE
AUTH=REPORT/'opening-authority.json'
SCHEDULE=REPORT/'opening-assignments.json'
REPLAY=REPORT/'opening-replay.json'


def prior():
    # Reconstruct signatures and reservations on the trusted host. Do not read any downstream outcomes.
    demos=ledger.authorize(roll.signed.CYCLE)
    rollin=ledger.authorize(roll.CYCLE,(demos,))
    a=ledger.authorize(valid.CYCLE,(demos,rollin),use='screen')
    b=ledger.authorize(q.CYCLE,(demos,rollin,a),use='screen')
    books=(demos,rollin,a,b)
    book=ledger.open_book(paired.CYCLE,books)
    doc=load(ledger.locked(paired.CYCLE))
    sig=bytes.fromhex(doc.pop('signature'))
    paired.authenticate(book.key,sig,serial(doc))
    check(doc['allocation']==digest(ledger.signed(paired.CYCLE)),'Prior allocation changed')
    for entry in doc['records']:ledger.ingest(book,entry)
    check(sorted(book.review)==list(map(tuple,doc['pairs'])),'Prior flags changed')
    if book.review:
        v=doc['distinct']
        book.clear_distinct(v['stamp'],bytes.fromhex(v['signature']))
    book.freeze(doc['head'])
    return (*books,book)


def assign(cfg):
    check(cfg['role']=='actor_rollin_fit' and cfg['parents']==4 and cfg['trials']==56,'Practice only')
    rows=[]
    rng=random.Random(cfg['seed']+1)
    earlier=(roll.SCHEDULE,valid.SCHEDULE,q.SCHEDULE,paired.SCHEDULE)
    for jitter,g in roll.new_groups(cfg['seed'],cfg['parents'],earlier):
        for layout in ('IO','OI'):
            goals=[[v.x,v.z] for v in PANEL]
            rng.shuffle(goals)
            for goal in goals:
                rows.append(dict(group=g,slot=digest(serial([CYCLE,g,goal,layout])),role=cfg['role'],
                      goal=goal,layout=layout,jitter=jitter,mode='flat2',gap=16,arm='both'))
    check(len(set(r['slot'] for r in rows))==56,'Duplicate starts')
    return rows


def components():
    arm='extra_demo'
    return (valid.WEIGHTS/arm,load(valid.FIT)['summary'][arm]['weights'],
            load(roll.CONTEXT)['context']['model'])


def register():
    cfg=load(PLAN)
    check(not STORE.exists() and not AUTH.exists() and cfg['design']==digest(DESIGN)
          and not any(cfg[k] for k in ('external','review','promotion','confirmation','fit_online')),
          'Invalid permission')
    old=load(study.RESULT)
    check(old['authority']==digest(study.AUTH) and old['stats']['actor_rollin_fit']['partial_groups']==3
          and old['stats']['demo_fit']['partial']==0,'Missing practice evidence')
    verify(ROOT,load(roll.AUTH)['sources'])
    actor=load(valid.AUTH)['models']['extra_demo']
    check(load(q.AUTH)['models']['candidate']==actor,'Different model')
    with roll.bank(*components()) as (selected,_):
        check(actor==selected.identity,'Unverified actor')
    rows=assign(cfg)
    ledger.allocate(CYCLE,PLAN,rows,actor,prior())
    publish(SCHEDULE,dict(rows=rows))
    sources=[PLAN,SCHEDULE,DESIGN,ledger.signed(CYCLE),ledger.locked(paired.CYCLE),study.RESULT,
             roll.AUTH,q.AUTH,valid.AUTH,valid.FIT,roll.CONTEXT,components()[0]/'bundle.json',
             HERE/'opening_practice.py',HERE/'tests/test_opening_practice.py',HERE/'release_replay.py',
             HERE/'release_ledger.py',HERE/'shared_prefix.py',HERE/'release_rollin.py',HERE/'entry_replay.py',
             HERE/'release_actor.py',ROOT/'training/revision_v2/collect.py',
             ROOT/'sim/revisewam_v2/preparation.py',ROOT/'sim/revisewam_v2/scene.py',
             ROOT/'sim/revisewam_v22/readback.py',ROOT/'sim/rack_scene.py',ROOT/'sim/scene.py',
             ROOT/'training/revision_v21/instrument.py',*roll.motor.runtime_files(),*roll.instruments.sources()]
    publish(AUTH,dict(sources=hashes(sources),actor=actor,time_ns=time.time_ns(),
                    role=cfg['role'],external=False,review=False,promotion=False,confirmation=False))


def jobs():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    verify(ROOT,load(roll.AUTH)['sources'])
    rows=load(SCHEDULE)['rows']
    check(rows==assign(load(PLAN)) and digest(serial(rows))==load(ledger.signed(CYCLE))['rows']
          and auth['role']=='actor_rollin_fit','Wrong cohort')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['actor'],STORE,prior())


def worker(layout):
    check(layout in ('IO','OI'),'Invalid layout')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),roll.bank(*components()) as (actors,sensor):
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
            status=roll.execute(env,row,f,actors,sensor)
            book.capture(f.name,status)
            print('SIGNED',layout,i+1,len(todo),flush=True)


def audit():
    cv2.setNumThreads(1)
    rows=jobs()
    book=ledger.authorize(CYCLE,prior())
    random.Random(22073).shuffle(rows)
    records=[]
    with roll.bank(*components()) as (actors,sensor):
        check(actors.identity==load(AUTH)['actor'],'Unverified policy')
        for i,r in enumerate(rows):
            f=STORE/r['slot']
            check(book.sources[f.name].payload==digest(f/'seal.json'),'Different execution')
            records.append(replay.verify_trial(f,r,digest(AUTH),actors,sensor))
            print('VERIFIED',i+1,flush=True)
    publish(REPLAY,dict(records=records,assigned=len(rows),authority=digest(AUTH),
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
