"""Scoped motor eligibility on fresh paired starts. No training, promotion or score consumption."""
from collections import Counter
from contextlib import contextmanager,ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import random
import shutil
import sys
import time
import traceback
import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v2.actuator import dispatch
from training.revision_v2.sensors import tip_pose
from training.revision_v2.replay import camera,unpack
from training.revision_v21 import instrument,executor
from training.revision_v21.journal import claim
from training.revision_v21.recovery import host_available
from training.revision_v21.route_actor import RoutedActor
from . import release_valid as valid,release_rollin as roll,release_replay as replay,release_ledger as ledger
from . import joint,joint_audit,entry_audit,qualification,reviewer
from .contracts import ROOT,HERE,DESIGN,PANEL,OUT,load,digest,serial,publish,hashes,verify,check
from .events import Scope,SKILLS,reduce_events

REPORT=roll.REPORT
CYCLE='place-qualification'
PLAN=ROOT/'plans/revision-v22-placement-qualification.json'
AUTH=REPORT/'place-qualification-authority.json'
SCHEDULE=REPORT/'place-qualification-assignments.json'
RESULT=REPORT/'place-qualification-sensor.json'
LOCK=REPORT/'place-qualification-blind.json'
STORE=OUT/'place-qualification'
BLIND=OUT/'place-qualification-rgb'
GRADES=OUT/'scoring-only'/'place-qualification'
CACHE=OUT/'place-qualification-replay'
ARMS=('original','candidate')


def history():
    prior=valid.previous()
    book=ledger.authorize(valid.CYCLE,prior,use='screen')
    check(load(valid.VERDICT)['head']==book.head and load(valid.VERDICT)['authority']==digest(valid.AUTH),
          'Changed validation result')
    return (*prior,book)


def winner():
    data=load(valid.VERDICT)
    result=valid.summarize(data['records'])
    check(result['candidate'] in valid.ARMS and all(result[k]==data[k] for k in result)
          and data['promotion'] is False,'No approved development candidate')
    return result['candidate']


def assign(cfg):
    check(cfg['parents']==6 and cfg['trials']==168 and tuple(cfg['arms'])==ARMS and cfg['role']=='actor_qualify',
          'Changed qualification')
    rows=[]
    rng=random.Random(cfg['seed']+1)
    for jitter,group in roll.new_groups(cfg['seed'],6,(roll.SCHEDULE,valid.SCHEDULE)):
        for layout in ('IO','OI'):
            actions=[(a,[x.x,x.z]) for a in ARMS for x in PANEL]
            rng.shuffle(actions)
            for a,goal in actions:
                pair=digest(serial([group,layout,goal]))
                rows.append(dict(slot=digest(serial([pair,a])),group=group,pair=pair,layout=layout,
                      mode='flat2',gap=16,jitter=jitter,role='actor_qualify',arm='both',policy=a,goal=goal))
    check(len({r['slot'] for r in rows})==168 and set(Counter(r['pair'] for r in rows).values())=={2},
          'Incomplete qualification')
    return rows


@contextmanager
def workers():
    a=winner()
    files=load(valid.FIT)['summary'][a]['weights']
    with ExitStack() as stack:
        bank,sensor=stack.enter_context(roll.bank(valid.WEIGHTS/a,files,load(roll.CONTEXT)['context']['model']))
        check(bank.identity==load(valid.AUTH)['models'][a],'Candidate checkpoint drift')
        root=Path(stack.enter_context(TemporaryDirectory(prefix='qualification-')))
        original=RoutedActor(root)
        stack.callback(original.close)
        check(original.identity==load(roll.PARITY)['old'],'Baseline drift')
        models=dict(original=joint.Actors(bank.transit,original),candidate=bank)
        yield models,sensor,stack.enter_context(reviewer.clean())


def register():
    prior=history()
    cfg=load(PLAN)
    check(not AUTH.exists() and not any(p.exists() for p in (STORE,BLIND,GRADES)) and
          cfg['design']==digest(DESIGN) and not any(cfg[k] for k in ('training','confirmation','promotion')),
          'Ineligible assessment')
    valid.jobs()
    joint.verify_plan()
    rows=assign(cfg)
    with workers() as (models,_,_):
        ids={a:models[a].identity for a in ARMS}
    ledger.allocate(CYCLE,PLAN,rows,digest(serial(ids)),prior)
    publish(SCHEDULE,dict(rows=rows))
    files=[PLAN,DESIGN,valid.AUTH,valid.VERDICT,valid.FIT,SCHEDULE,roll.PARITY,ledger.signed(CYCLE),
           ledger.locked(valid.CYCLE),qualification.ACQUISITION,qualification.CONTROLS,entry_audit.MATCH,
           HERE/'release_qualify.py',HERE/'release_external.py',HERE/'tests/test_release_qualify.py',
           HERE/'joint_audit.py',HERE/'qualification.py',HERE/'events.py',HERE/'entry_audit.py',
           ROOT/'training/fixture_seat_evaluation/terminal.py',ROOT/'training/revision_v2/evaluate.py']
    publish(AUTH,dict(role='actor_qualify',sources=hashes(files),models=ids,reviewer=reviewer.verify_reviewer(),
                       candidate=winner(),promotion=False,confirmation=False,training=False,time_ns=time.time_ns()))


def jobs():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    valid.jobs()
    rows=load(SCHEDULE)['rows']
    check(rows==assign(load(PLAN)) and winner()==auth['candidate'],'Changed population or policy')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,digest(serial(load(AUTH)['models'])),STORE,history())


def read_rgb(f,status,judge):
    if status!='withdrawn':return dict(answer='u',packet=None)
    views=np.stack([camera(f/(t+'-'+k+'.png')) for t in ('start','settled')
                    for k in ('comparison','workspace')])
    y=judge(views)
    check(y.instrument==load(AUTH)['reviewer'],'Changed RGB instrument')
    return dict(answer=y.answer,packet=y.pixels)


def worker(layout):
    check(layout in ('IO','OI'),'Unknown layout')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),workers() as (models,sensor,judge):
        check({a:m.identity for a,m in models.items()}==load(AUTH)['models'],'Policy drift')
        roll.resource_check()
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,r in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Pause before lease')
            f=STORE/r['slot']
            claim(f,r,digest(AUTH))
            status=roll.execute(env,r,f,models[r['policy']],sensor)
            book.capture(f.name,status)
            result=read_rgb(f,status,judge)
            note=BLIND/(f.name+'.json')
            publish(note,dict(result,slot=f.name,seal=digest(f/'seal.json'),locked_ns=time.time_ns()))
            if status=='withdrawn':
                # A write-only audit sink. The controller never receives this packet.
                publish(GRADES/note.name,dict(env.audit_only(),blind=digest(note),seal=digest(f/'seal.json')))
            print('SIGNED QUALIFICATION',layout,i+1,len(todo),status,flush=True)


def close():
    rows=jobs()
    if not ledger.locked(CYCLE).exists():recorder(rows).finish()
    book=ledger.authorize(CYCLE,history(),use='screen')
    evidence={}
    for r in rows:
        slot=r['slot']
        path=BLIND/(slot+'.json')
        note=load(path)
        check(note['slot']==slot and note['seal']==book.sources[slot].payload and
              note['locked_ns']>book.sources[slot].finished,'Detached optical decision')
        evidence[slot]=digest(path)
    publish(LOCK,dict(sources=evidence,head=book.head,authority=digest(AUTH),closed_ns=time.time_ns()))


def read_trial(r,actors,optical,judge,book,lock):
    f=STORE/r['slot']
    slot=f.name
    check(digest(f/'seal.json')==book.sources[slot].payload,'Unsigned evidence')
    result=replay.verify_trial(f,r,digest(AUTH),actors,optical)
    info=load(f/'outcome.json')
    m=unpack(f/'motion.npz')
    cmd=load(f/'command.json')
    note=BLIND/(slot+'.json')
    check(lock['sources'][slot]==digest(note),'Changed blind decision')
    y=load(note)
    check(all(y[k]==v for k,v in read_rgb(f,info['status'],judge).items()),'Optical disagreement')
    e=reduce_events(Scope(SKILLS,True),joint_audit.turns(m,info),m['q'],m['targets'],
                    joint_audit.termination(info['status']),y['answer'])
    # Second independent decoder pass with black images at fresh skill boundaries.
    # Numeric goal, measured history and the original entry measurement stay fixed.
    actors.started=False
    actors.place.features=None
    if info.get('arrived') is True:
        actors.place.features=load(f/'admission.json')['measurement']['parameters'][:6]
    response=dict.fromkeys(SKILLS,0.)
    last=-1
    crops=unpack(f/'images.npz')['crops']
    for p,pixel,applied in instrument.packets(f,m,info,cmd,crops):
        fresh=p.stage!=last
        if fresh:
            p=replace(p,workspace=np.zeros_like(p.workspace),wrist=np.zeros_like(p.wrist))
        raw,_=actors.predict(p,pixel,'P1')
        if fresh and applied:
            response[SKILLS[p.stage]]=float(abs(dispatch(p.q[-1],raw[:8])-m['targets'][p.tick]).max())
        last=p.stage
        if last==2:break
    raw=np.fromfile(f/'motor.bin',executor.LOG)
    local=cmd['local']
    closed=np.flatnonzero((m['stage']==0)&(m['q'][1:,7:].sum(1)<=.038))
    contact=None
    if len(closed):
        pos=tip_pose(m['q'][closed[0]+1])[0]
        contact=float((pos[:2]-np.array(local['tab_xyz'][:2]))@np.asarray(local['tab_axis'])*1000)
    early=bool((m['targets'][m['stage']==1,7:].sum(1)>=.045).any())
    return dict(result,response=response,events=e.pack(),contact=contact,early=early,policy=r['policy'],
                max_ns=int(max(raw['ns'],default=0)),reset=dict(local,joints=m['q'][0].tolist()),
                blind=digest(note),lock=digest(LOCK))


def audit():
    rows=jobs()
    lock=load(LOCK)
    book=ledger.authorize(CYCLE,history(),use='screen')
    check(lock['head']==book.head and lock['authority']==digest(AUTH),'Changed signed chain')
    random.Random(2212).shuffle(rows)
    cv2.setNumThreads(1)
    with workers() as (models,optical,judge):
        check({a:m.identity for a,m in models.items()}==load(AUTH)['models'],'Changed model')
        for i,r in enumerate(rows):
            path=CACHE/(r['slot']+'.json')
            if not path.exists():
                value=read_trial(r,models[r['policy']],optical,judge,book,lock)
                publish(path,value)
            check(load(path)['lock']==digest(LOCK),'Wrong cache')
            print('REPRODUCED',i+1,flush=True)


def paired(rows,lookup):
    pairs=[]
    limits=load(entry_audit.MATCH)['matching']
    for r in rows:
        if r['policy']!='original':continue
        a,x=lookup[('original',r['pair'])]
        b,y=lookup[('candidate',r['pair'])]
        pairs.append(dict(pair=r['pair'],parent=r['group'],original=a,candidate=b,
                           compatible=entry_audit.compatible(x,y,limits)))
    check(len(pairs)==42 and len({r['pair'] for r in pairs})==42,'Incomplete pairing')
    return dict(records=pairs,gains=sum(p['compatible'] and p['original'] is False and
                      p['candidate'] is True for p in pairs),losses=sum(p['original'] is True and
                      p['candidate'] is not True for p in pairs),unmatched=sum(not p['compatible'] for p in pairs),
                      unknown=sum(p['original'] is None or p['candidate'] is None for p in pairs))


def summary():
    rows=jobs()
    lock=load(LOCK)
    auth=load(AUTH)
    check(ledger.authorize(CYCLE,history(),use='screen').head==lock['head'],'Changed enrollment')
    records={}
    for r in rows:
        k=r['slot']
        x=load(CACHE/(k+'.json'))
        check(x['lock']==digest(LOCK) and x['slot']==k and x['policy']==r['policy'] and
              x['blind']==lock['sources'][k] and x['seal']==digest(STORE/k/'seal.json'),'Detached assessment')
        records[k]=x
    stats={}
    for layout in ('IO','OI'):
        table={}
        lookup={}
        population=[r for r in rows if r['layout']==layout]
        for arm in ARMS:
            sensitivity=dict.fromkeys(SKILLS,0.)
            cohort=[]
            for r in population:
                if r['policy']!=arm:continue
                t=records[r['slot']]
                e=joint_audit.restore(t)
                for k in SKILLS:sensitivity[k]=max(sensitivity[k],t['response'][k])
                lookup[arm,r['pair']]=e.Y.value,t['reset']
                cohort.append(qualification.Competence(r['slot'],r['group'],r['mode'],auth['models'][arm],layout,
                    tuple(r['goal']),e,joint_audit.termination(t['status']),t['contact'],t['early'],
                    0,0,t['max_ns'],True))
            table[arm]=dict(metrics=qualification.summarize(cohort,sensitivity),response=sensitivity)
        stats[layout]=dict(arms=table,paired=paired(population,lookup))
    passed=all(t['arms']['candidate']['metrics']['screened'] and not t['paired']['losses']
               and not t['paired']['unmatched'] for t in stats.values())
    publish(RESULT,dict(authority=digest(AUTH),lock=digest(LOCK),records=records,stats=stats,
                   assigned=len(rows),sensor_screen=passed,task_qualified=False,
                   promotion=False,confirmation=False))
    print('One-family sensor screen',passed,flush=True)


def main():
    stages=dict(register=register,close=close,audit=audit,summary=summary)
    if sys.argv[1] in stages:stages[sys.argv[1]]()
    else:
        try:worker(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)


if __name__=='__main__':main()
