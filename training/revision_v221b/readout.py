"""Rebuild all 112 closed-loop traces and freeze the sensor-only opportunity result."""
from dataclasses import asdict
from pathlib import Path
import random
import time
import sys
import cv2
import numpy as np
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import nest_crop
from training.revision_v21 import executor
from training.revision_v22 import joint_audit
from . import replay as legacy
from training.revision_v22.events import Scope,SKILLS,reduce_events
from training.revision_v22.contracts import load,hashes,verify,digest,publish,check,ROOT,serial
from training.revision_v221 import analysis
from . import screen as t

AUTH=t.REPORT/'readout-authority.json'
CACHE=t.BASE/'replay'


def register():
    check(not any(p.exists() for p in (t.ledger.locked(t.CYCLE),t.LOCK,t.RESULT,t.SCORE,CACHE)),
          'Readout must be frozen before roster closure')
    rows=t.jobs()
    files=[t.AUTH,t.SCHEDULE,t.PLAN,t.SPEC,t.prior.HERE/'analysis.py',t.HERE/'replay.py',t.HERE/'readout.py',t.HERE/'independent.py',
           t.HERE/'tests/test_analysis.py',ROOT/'training/revision_v2/evaluate.py',
           ROOT/'training/fixture_seat_evaluation/terminal.py',ROOT/'training/revision_v22/opportunity.py']
    publish(AUTH,dict(sources=hashes(files),schedule=digest(serial(rows)),created=time.time_ns(),
         replay_seed=24422,scope='All starts, shuffled episode order, forward within each episode. '
         'The independent scorer cannot run until the full sensor verdict is immutable.'))


def locks():
    verify(ROOT,load(AUTH)['sources'])
    rows=t.jobs()
    book=t.authorized()
    lock=load(t.LOCK)
    check(lock['authority']==digest(t.AUTH) and lock['head']==book.head and
          load(AUTH)['schedule']==digest(serial(rows)) and
          load(AUTH)['created']<max(s.finished for s in book.sources.values()) and
          set(lock['sources'])==set(book.slots),'Bad readout timeline')
    for row in rows:
        k=row['slot']
        note=t.BLIND/(k+'.json')
        y=load(note)
        check(lock['sources'][k]==digest(note) and y['slot']==k and
              y['seal']==book.sources[k].payload==digest(t.STORE/k/'seal.json') and
              book.sources[k].finished<y['locked_ns']<lock['closed_ns'],'Unbound optical response')
    return rows,book,lock


def view(row,actors,judge):
    f=t.STORE/row['slot']
    m=unpack(f/'motion.npz')
    record=legacy.verify_trial(f,row,actors)
    out=load(f/'outcome.json')
    command=load(f/'command.json')
    y=load(t.BLIND/(f.name+'.json'))
    check(all(y[k]==v for k,v in t.read_rgb(f,out['status'],judge).items()),'Review replay failed')
    outcome=reduce_events(Scope(SKILLS,True),joint_audit.turns(m,out),m['q'],m['targets'],
                           joint_audit.termination(out['status']),y['answer'])
    clear=outcome.O.value is True and outcome.W.value is True
    log=np.fromfile(f/'motor.bin',executor.LOG)
    check(record['calls']==len(log) and not log['override'].any(),'Unexpected override')
    return dict(record,reset=dict(**command['local'],joints=m['q'][0].tolist()),
           rgb=y['answer'],blind=digest(t.BLIND/(f.name+'.json')),lock=digest(t.LOCK),
           events=outcome.pack(),win=outcome.Y.value,clear=clear,
           clear_miss=bool(clear and outcome.S.value is False),
           clamps=int(((log['reason']&3)>0).sum()),actor=actors.identity)


def replay(again=False):
    rows,book,lock=locks()
    cv2.setNumThreads(1)
    random.Random(load(AUTH)['replay_seed']).shuffle(rows)
    with t.bank() as (actors,judge):
        check(actors.identity==load(t.AUTH)['actor'],'Changed motor')
        for i,r in enumerate(rows):
            k=r['slot']
            p=CACHE/(k+'.json')
            if not p.exists() or again:
                answer=view(r,actors,judge)
                if again:check(serial(answer)==serial(load(p)),'Independent replay changed')
                else:publish(p,answer)
            item=load(p)
            check(item['slot']==k and item['seal']==book.sources[k].payload and
                  item['blind']==lock['sources'][k] and item['lock']==digest(t.LOCK),'Cache substitution')
            print('VERIFIED',i+1,len(rows),flush=True)


def analyze():
    rows,book,lock=locks()
    cfg=load(t.PLAN)
    limits=load(t.entry_audit.MATCH)['matching']
    records=[]
    images={}
    for r in rows:
        k=r['slot']
        f=t.STORE/k
        x=load(CACHE/(k+'.json'))
        check(x['slot']==k and x['actor']==load(t.AUTH)['actor'] and x['seal']==book.sources[k].payload
              and x['blind']==lock['sources'][k] and x['lock']==digest(t.LOCK),'Changed replay')
        frame=f/'start-workspace.png'
        check(load(f/'seal.json')[frame.name]==digest(frame),'Bad observation')
        images[k]=nest_crop(camera(frame))
        check(np.array_equal(images[k],unpack(f/'images.npz')['crops'][0,3]),'Rack crop drift')
        records.append(dict(x,**{key:r[key] for key in ('group','layout','ordinal','repeat','goal','match')}))
    flags=analysis.matching(records,limits)
    for r in records:r.update(flags[r['slot']])
    contrast=analysis.visibility(records,images)
    return dict(records=records,summary=analysis.sensor_summary(records,contrast,cfg),head=book.head,
                authority=digest(t.AUTH),readout=digest(AUTH),lock=digest(t.LOCK),
                external=False,promotion=False,training=False,confirmation=False,routing=False)


if __name__=='__main__':
    op=sys.argv[1]
    if op=='register':register()
    elif op=='replay':replay()
    elif op=='verify':replay(True)
    elif op=='lock':
        check(not t.SCORE.exists(),'Late readout')
        value=analyze()
        publish(t.RESULT,dict(value,closed_ns=time.time_ns()))
    else:raise ValueError('Invalid readout operation')
