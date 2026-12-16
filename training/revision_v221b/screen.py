"""Candidate B only. The previous A screen and controller are immutable."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import asdict
import os
import random
import sys
import shutil
import time
import traceback
import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v2.replay import camera
from training.revision_v21 import contracts as old,contrast_collect,executor,journal
from training.revision_v21.journal import claim
from training.revision_v21.recovery import host_available
from training.revision_v22 import (release_ledger as ledger,release_rollin as roll,reviewer,
                                 opportunity,parent_space,entry_audit)
from training.revision_v22.response import Logged
from training.revision_v22.registry import Registry,Allocation,authenticate,envelope
from training.revision_v22.contracts import (ROOT,DESIGN,check,serial,digest,hashes,
                                           load,verify,publish,PickupV2)
from training.revision_v221 import screen as prior

HERE=Path(__file__).resolve().parent
PLAN=ROOT/'plans/revision-v221b-candidate-b.json'
SPEC=ROOT/'REVISEWAM_2_2_1B_PROTOCOL.md'
REPORT=ROOT/'reports/revision-v221b-20261215'
BASE=ROOT/'outputs/revision-v221b-20261215'
STORE=BASE/'candidate-b'
BLIND=BASE/'locked-rgb'
SINK=BASE/'scoring-only'
CYCLE='v221-candidate-b'
SCHEDULE=REPORT/'assignments.json'
AUTH=REPORT/'authority.json'
LOCK=REPORT/'blind-lock.json'
RESULT=REPORT/'sensor-verdict.json'
SCORE=REPORT/'independent-score.json'
ROLE='opportunity_dev'
CONTRAST=old.REPORT/'contrast_probe-authority.json'
BASELINE=old.PARENT/'bundle.json'
ACTORS=old.OUT/'actors/bundle.json'


def history():
    return (*prior.history(),prior.authorized())


def identity():
    cfg=load(PLAN)
    ctx=journal.verify_authority('contrast_probe',digest(CONTRAST))
    check(ctx['candidate']==cfg['policy']=='P1' and ctx['bundle']==digest(ACTORS)==cfg['actor']
          and cfg['baseline']==digest(BASELINE) and not ctx['updates'],'Policy drift')
    verify(old.PARENT,load(BASELINE))
    verify(ACTORS.parent,load(ACTORS))
    return digest(serial([cfg['actor'],cfg['baseline'],cfg['policy'],reviewer.verify_reviewer()]))


def assign(c):
    check(c['design']==digest(DESIGN) and c['role']==ROLE and c['parents']==4 and c['trials']==112
          and c['repeats']==2 and tuple(map(tuple,c['intents']))==opportunity.SEVEN
          and c['layouts']==['IO','OI'] and c['mode']=='free' and c['gap'] is None
          and not any(c[k] for k in ('training','promotion','routing','confirmation')),'Invalid design')
    rng=random.Random(c['seed']+1)
    rows=[]
    previous=(*prior.last.HISTORY,prior.last.SCHEDULE,prior.SCHEDULE)
    for j,(jitter,parent) in enumerate(parent_space.draw(c['seed'],4,previous)):
        for layout in c['layouts']:
            menu=digest(serial([CYCLE,parent,layout]))
            tasks=[(a,i) for a in c['intents'] for i in range(2)]
            rng.shuffle(tasks)
            for a,i in tasks:
                rows.append(dict(group=parent,match=menu,slot=digest(serial([menu,a,i])),ordinal=j,
                    jitter=jitter,role=ROLE,layout=layout,mode='free',gap=None,arm='P1',goal=a,repeat=i))
    check(len({x['slot'] for x in rows})==112 and len({x['match'] for x in rows})==8,'Wrong panel')
    return rows


film=prior.film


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
    with TemporaryDirectory(prefix='rw221b-') as tmp,reviewer.clean() as judge:
        policy=executor.isolated(Path(tmp),load(PLAN)['actor'])
        try:
            check(policy.identity==digest(ACTORS),'Unverified P1')
            yield policy,judge
        finally:policy.close()


def register():
    cfg=load(PLAN)
    check(not any(p.exists() for p in (AUTH,SCHEDULE,STORE,BLIND,SINK,ledger.signed(CYCLE),LOCK,RESULT,SCORE)),
          'Screen already registered')
    bundle=identity()
    rows=assign(cfg)
    roll.resource_check()
    with bank():roll.resource_check()
    files=[DESIGN,SPEC,PLAN,CONTRAST,ACTORS,BASELINE,entry_audit.MATCH,reviewer.FREEZE,
           prior.SCHEDULE,prior.AUTH,prior.REPORT/'verification.json',ledger.locked(prior.CYCLE),
           HERE/'screen.py',HERE/'tests/test_screen.py',ROOT/'sim/revisewam_v221/candidate_b.py',
           ROOT/'training/revision_v221/screen.py',ROOT/'sim/revisewam_v22/readback.py',
           ROOT/'training/fixture_seat_evaluation/terminal.py',ROOT/'training/revision_v2/evaluate.py',
           *(ROOT/k for k in load(CONTRAST)['sources']),
           *(ROOT/'training/revision_v22'/(n+'.py') for n in ('response','registry','release_ledger',
             'opportunity','parent_space','reviewer','events','joint_audit','entry_audit','clearance_replay')),
           *(ROOT/'training/revision_v21'/(n+'.py') for n in ('face','face_fit','face_isolation','inspector_rgb')),
           ROOT/'sim/scene.py',ROOT/'sim/rack_scene.py',ROOT/'sim/cameras.py']
    code=hashes(files)
    allocate(rows,bundle,history())
    publish(SCHEDULE,dict(rows=rows,film=film(rows)))
    code.update(hashes([SCHEDULE,ledger.signed(CYCLE)]))
    publish(AUTH,dict(sources=code,actor=cfg['actor'],baseline=cfg['baseline'],bundle=bundle,
            reviewer=reviewer.verify_reviewer(),created=time.time_ns(),role=ROLE,training=False,
            promotion=False,confirmation=False,routing=False))


def jobs():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    cfg=load(PLAN)
    rows=assign(cfg)
    cert=load(ledger.signed(CYCLE))
    check(identity()==auth['bundle']==cert['bundle'] and auth['actor']==cfg['actor'] and auth['role']==ROLE
          and load(SCHEDULE)==dict(rows=rows,film=film(rows)) and cert['rows']==digest(serial(rows))
          and cert['plan']==digest(PLAN) and not any(auth[k] for k in ('promotion','routing','training','confirmation')),
          'Registration drift')
    return rows


class Trace(contrast_collect.Trace):
    def step(self,target):
        super().step(target)
        check(np.array_equal(target,self.env.rows[-1]),'Actuator readback changed')
        self.actual.write(np.asarray(self.env.rows[-1],np.float32).tobytes())


def execute(env,row,f,policy):
    tr=Trace(Logged(env),f,env.prepare(row),'actor')
    tr.info.update(role=ROLE,bundle=load(AUTH)['bundle'])
    with (f/'readback.bin').open('xb',buffering=0) as tr.actual:
        status=executor.execute(tr,PickupV2(*row['goal']),policy,'P1')
        tr.finish(status)
    check(len(tr.targets)==len(tr.env.rows),'Lost readback')
    return status


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['bundle'],STORE,history())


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
    with lease(1),bank() as (actors,judge):
        roll.resource_check()
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
             kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v221.candidate_b import make
        env=make(layout)
        for i,row in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(BASE).free>15_000_000_000,'Pause before lease')
            f=STORE/row['slot']
            claim(f,row,key)
            status=execute(env,row,f,actors)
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
