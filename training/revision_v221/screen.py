"""One disjoint 2.2.1 development screen. No fitting, routing or promotion."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import os
import random
import shutil
import sys
import time
import traceback

import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v2.replay import camera
from training.revision_v21.journal import claim
from training.revision_v21.recovery import host_available
from training.revision_v22 import (carry_choice_live as last,release_qualify as original,
    opening_practice,release_rollin as roll,release_ledger as ledger,reviewer,opportunity,parent_space)
from training.revision_v22.contracts import (ROOT,DESIGN,check,serial,digest,hashes,load,
                                           verify,publish)
from training.revision_v22.registry import Registry,Allocation,authenticate,envelope

HERE=Path(__file__).resolve().parent
PLAN=ROOT/'plans/revision-v221-candidate-a.json'
SPEC=ROOT/'REVISEWAM_2_2_1_PROTOCOL.md'
REPORT=ROOT/'reports/revision-v221-20261215'
BASE=ROOT/'outputs/revision-v221-20261215'
STORE=BASE/'candidate-a'
BLIND=BASE/'locked-rgb'
SINK=BASE/'scoring-only'
CYCLE='v221-candidate-a'
SCHEDULE=REPORT/'assignments.json'
AUTH=REPORT/'authority.json'
LOCK=REPORT/'blind-lock.json'
RESULT=REPORT/'sensor-verdict.json'
SCORE=REPORT/'independent-score.json'
ROLE='opportunity_dev'


def history():
    books=last.previous()
    previous=ledger.authorize(last.CYCLE,books,use='screen')
    check(len(books)==16 and len(previous.sources)==144,'Motor history incomplete')
    return (*books,previous)


def assign(c):
    check(c['design']==digest(DESIGN) and c['role']==ROLE and c['parents']==4 and c['trials']==112
          and c['repeats']==2 and tuple(map(tuple,c['intents']))==opportunity.SEVEN
          and c['layouts']==['IO','OI'] and c['mode']=='flat2' and c['gap']==16
          and not any(c[k] for k in ('training','promotion','routing','confirmation')),'Invalid design')
    rng=random.Random(c['seed']+1)
    rows=[]
    for j,(jitter,parent) in enumerate(parent_space.draw(c['seed'],4,(*last.HISTORY,last.SCHEDULE))):
        for layout in c['layouts']:
            menu=digest(serial([CYCLE,parent,layout]))
            tasks=[(a,i) for a in c['intents'] for i in range(2)]
            rng.shuffle(tasks)
            for a,i in tasks:
                rows.append(dict(group=parent,match=menu,slot=digest(serial([menu,a,i])),ordinal=j,
                    jitter=jitter,role=ROLE,layout=layout,mode='flat2',gap=16,arm='both',goal=a,repeat=i))
    check(len({x['slot'] for x in rows})==112 and len({x['match'] for x in rows})==8 and
          set(Counter(r['match'] for r in rows).values())=={14},'Incomplete menu')
    return rows


def film(rows):
    return [[next(r['slot'] for r in rows if r['ordinal']==0 and r['repeat']==0 and
                 r['layout']==l and tuple(r['goal'])==a) for l in ('IO','OI')] for a in opportunity.SEVEN]


def allocate(rows,bundle,books):
    signer=ledger.private()
    public=signer.public_key().public_bytes_raw()
    items=tuple(Allocation(r['slot'],r['group'],ROLE,'route',CYCLE,bundle,digest(serial(r['jitter'])))
                for r in rows)
    stamp=time.time_ns()
    parent=books[-1].head
    scope=digest(serial([digest(PLAN),digest(serial(rows))]))
    sig=signer.sign(envelope('allocation',scope,parent,stamp,items))
    book=Registry(public,scope,parent,stamp,items,sig,prior=books)
    publish(ledger.signed(CYCLE),dict(cycle=CYCLE,scope=scope,plan=digest(PLAN),rows=digest(serial(rows)),
            bundle=bundle,public=public.hex(),created=stamp,signature=sig.hex(),parent=parent,root=book.root,
            allocations=[asdict(a) for a in items]))


def authorized():
    book=ledger.open_book(CYCLE,history())
    record=load(ledger.locked(CYCLE))
    authenticate(book.key,bytes.fromhex(record.pop('signature')),serial(record))
    check(record['allocation']==digest(ledger.signed(CYCLE)),'Allocation mismatch')
    for item in record['records']:ledger.ingest(book,item)
    check(sorted(book.review)==list(map(tuple,record['pairs'])),'Different flags')
    if book.review:
        resolution=record['distinct']
        book.clear_distinct(resolution['stamp'],bytes.fromhex(resolution['signature']))
    book.freeze(record['head'])
    book.authorize(ROLE,'screen','route',tuple(book.slots),cycle=CYCLE,expected=record['head'])
    return book


@contextmanager
def bank():
    with roll.bank(*opening_practice.components()) as (actors,optical),reviewer.clean() as judge:
        check(actors.identity==load(PLAN)['actor']==load(original.AUTH)['models']['candidate']
              ==load(opening_practice.AUTH)['actor'],'Wrong policy')
        yield actors,optical,judge


def sources():
    directory,weights,_=opening_practice.components()
    return [DESIGN,SPEC,PLAN,last.SCHEDULE,original.AUTH,original.valid.FIT,opening_practice.AUTH,
        original.entry_audit.MATCH,roll.WEIGHTS,roll.calibrate.RESULT,roll.CONTEXT,reviewer.FREEZE,
        directory/'bundle.json',*(directory/k for k in weights),*roll.instruments.sources(),
        *roll.motor.runtime_files(),*(ROOT/k for k in load(opening_practice.AUTH)['sources']),
        *(ROOT/k for k in load(last.AUTH)['sources']),
        *(ROOT/'training/revision_v22'/(n+'.py') for n in ('opportunity','registry','release_ledger',
         'release_qualify','release_rollin','release_replay','entry_audit','entry_replay','parent_space',
         'opening_practice','events','joint','joint_audit','reviewer','carry_choice_live')),
        ROOT/'training/fixture_seat_evaluation/terminal.py',ROOT/'training/revision_v2/evaluate.py',
        ROOT/'sim/revisewam_v221/candidate_a.py',HERE/'screen.py',HERE/'tests/test_screen.py']


def register():
    cfg=load(PLAN)
    check(not any(p.exists() for p in (AUTH,SCHEDULE,STORE,BLIND,SINK,ledger.signed(CYCLE),LOCK,RESULT,SCORE)),
          'Screen already registered')
    for key in (original.AUTH,opening_practice.AUTH,last.AUTH):verify(ROOT,load(key)['sources'])
    roll.resource_check()
    rows=assign(cfg)
    judge=reviewer.verify_reviewer()
    check(judge==load(original.AUTH)['reviewer'] and load(original.AUTH)['candidate']=='extra_demo',
          'Reviewer or actor changed')
    with bank() as (actors,_,_):
        actor=actors.identity
        roll.resource_check()
    files=hashes(sources())
    allocate(rows,actor,history())
    publish(SCHEDULE,dict(rows=rows,film=film(rows)))
    files.update(hashes([SCHEDULE,ledger.signed(CYCLE),ledger.locked(last.CYCLE)]))
    publish(AUTH,dict(sources=files,actor=actor,reviewer=judge,created=time.time_ns(),role=ROLE,
        training=False,promotion=False,confirmation=False,routing=False))


def jobs():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    cfg=load(PLAN)
    rows=assign(cfg)
    cert=load(ledger.signed(CYCLE))
    check(auth['actor']==cfg['actor']==cert['bundle'] and auth['role']==ROLE and
          load(SCHEDULE)==dict(rows=rows,film=film(rows)) and cert['rows']==digest(serial(rows))
          and cert['plan']==digest(PLAN) and not any(auth[k] for k in ('promotion','routing','training','confirmation')),
          'Registration drift')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['actor'],STORE,history())


def read_rgb(f,status,judge):
    if status!='withdrawn':return dict(answer='u',packet=None)
    frames=np.stack([camera(f/(t+'-'+v+'.png')) for t in ('start','settled') for v in ('comparison','workspace')])
    y=judge(frames)
    check(y.instrument==load(AUTH)['reviewer'] and y.pixels==digest(frames.tobytes()),'Review identity')
    return dict(answer=y.answer,packet=y.pixels)


def worker(layout):
    check(layout in ('IO','OI'),'Unknown layout')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    check(all((BLIND/(k+'.json')).is_file() for k in book.book.sources),'Earlier lease incompletely locked')
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    key=digest(AUTH)
    with lease(1),bank() as (actors,sensor,judge):
        roll.resource_check()
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
             kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v221.candidate_a import make
        env=make(layout)
        for i,row in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(BASE).free>15_000_000_000,'Pause before lease')
            f=STORE/row['slot']
            claim(f,row,key)
            status=roll.execute(env,row,f,actors,sensor)
            book.capture(f.name,status)
            result=read_rgb(f,status,judge)
            note=BLIND/(f.name+'.json')
            publish(note,dict(result,slot=f.name,seal=digest(f/'seal.json'),locked_ns=time.time_ns()))
            if status=='withdrawn':
                publish(SINK/note.name,dict(env.audit_only(),blind=digest(note),seal=digest(f/'seal.json')))
            print('SIGNED',layout,i+1,len(todo),flush=True)


def close():
    rows=jobs()
    if not ledger.locked(CYCLE).exists():recorder(rows).finish()
    book=authorized()
    evidence={}
    for row in rows:
        k=row['slot']
        f=BLIND/(k+'.json')
        y=load(f)
        check(y['slot']==k and y['seal']==book.sources[k].payload and
              y['locked_ns']>book.sources[k].finished,'Detached blind call')
        evidence[k]=digest(f)
    publish(LOCK,dict(sources=evidence,head=book.head,authority=digest(AUTH),closed_ns=time.time_ns()))


if __name__=='__main__':
    op=sys.argv[1]
    if op=='register':register()
    elif op=='close':close()
    else:
        try:worker(op)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
