"""M2 development. A three-way assigned comparison of unassisted learned PLACE policies."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import random
import os
import sys
import time
import shutil
import traceback

import numpy as np
import cv2
import torch
from training.revision_v2.collect import lease
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import tip_pose
from training.revision_v2.features import robot
from training.revision_v2.policy import tensor
from training.revision_v2.actuator import event
from training.revision_v2.contracts import DEST
from training.revision_v21 import executor,opening
from training.revision_v21.journal import claim
from training.revision_v21.recovery import host_available
from . import completion_fit as fit,completion_port as port,completion_layout as parity
from . import release_rollin as roll,release_replay as replay,release_ledger as ledger,reviewer
from . import joint,joint_audit,temporal_validation as legacy,parent_space as space
from .release_actor import predicted_frame
from .events import reduce_events,Scope,SKILLS
from .contracts import ROOT,HERE,OUT,DESIGN,PANEL,check,digest,serial,verify,hashes,publish,load

CYCLE='completion-validation'
PLAN=ROOT/'plans/revision-v22-completion-live.json'
STORE=OUT/CYCLE
REPORT=fit.REPORT
AUTH=REPORT/'validation-authority.json'
SCHEDULE=REPORT/'validation-assignments.json'
RESULT=REPORT/'validation-result.json'
BLIND=REPORT/'validation-blind.json'
ARMS=fit.ARMS


def previous():
    before=fit.practice.previous()
    return (*before,ledger.authorize(fit.practice.CYCLE,before))


def assign(cfg):
    check(cfg['role']=='actor_valid' and cfg['parents']==3 and cfg['trials']==126 and
          tuple(cfg['arms'])==ARMS,'Wrong role')
    rng=random.Random(cfg['seed']+1)
    rows=[]
    for jitter,g in space.draw(cfg['seed'],3,(fit.practice.past.SCHEDULE,fit.practice.SCHEDULE)):
        for rack in ('IO','OI'):
            arms=[(a,[p.x,p.z]) for a in ARMS for p in PANEL]
            rng.shuffle(arms)
            for name,goal in arms:
                pair=digest(serial([CYCLE,g,rack,goal]))
                rows.append(dict(group=g,slot=digest(serial([pair,name])),pair=pair,policy=name,
                    role='actor_valid',goal=goal,layout=rack,arm='both',gap=16,mode='flat2',jitter=jitter))
    check(len({r['slot'] for r in rows})==126 and set(Counter(r['pair'] for r in rows).values())=={3},
          'Lost triplets')
    return rows


def film_slots(rows):
    group=rows[0]['group']
    return [[next(r['slot'] for r in rows if r['group']==group and r['layout']==rack and
                  r['goal']==goal and r['policy']==arm) for arm in ARMS]
            for rack in ('IO','OI') for goal in ([-12,13],[12,13],[12,17])]


def certified():
    parity.verify_code()
    p=load(port.RESULT)
    admission=port.eligible()
    check(p['fit']==digest(fit.RESULT) and p['authority']==digest(port.AUTH)
          and p['layout']==digest(parity.AUTH) and len(p['entries'])==94 and
          set(p['entries'])=={r['slot'] for r in admission['records'] if r['present']}
          and all(set(x)=={'wire','feedback','finish'} for x in p['entries'].values()),'Unverified port')
    return p['workers']


@contextmanager
def workers():
    expected=certified()
    with roll.bank(*fit.source()) as (base,optical),port.worker('finish') as a,port.worker('feedback') as b:
        check(expected==dict(finish=a.identity,feedback=b.identity) and
              base.identity==load(fit.practice.AUTH)['actor'],'Changed motor identity')
        yield dict(original=base,finish=joint.Actors(base.transit,a),feedback=joint.Actors(base.transit,b)),optical


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and not any(cfg[k] for k in
          ('training','external','confirmation','promotion')) and
          not any(x.exists() for x in (STORE,AUTH,SCHEDULE,ledger.signed(CYCLE))),'No authority')
    rows=assign(cfg)
    roll.resource_check()
    judge=reviewer.verify_reviewer()
    with workers() as (actors,_):
        models={k:v.identity for k,v in actors.items()}
        check(len(set(models.values()))==3,'Model collision')
        roll.resource_check()
    ledger.allocate(CYCLE,PLAN,rows,digest(serial(models)),previous())
    publish(SCHEDULE,dict(rows=rows,film=film_slots(rows)))
    paths=[DESIGN,PLAN,SCHEDULE,fit.AUTH,fit.PLAN,fit.RESULT,fit.MOTOR/'bundle.json',fit.HEAD/'bundle.json',
           port.AUTH,port.RESULT,parity.AUTH,ledger.signed(CYCLE),ledger.locked(fit.practice.CYCLE),
           reviewer.FREEZE,roll.calibrate.RESULT,roll.WEIGHTS,roll.CONTEXT,opening.FIT,
           ROOT/'plans/revision-v22-placement-validation.json',ROOT/'sim/revisewam_v2/scene.py',
           ROOT/'sim/revisewam_v2/preparation.py',ROOT/'sim/revisewam_v22/readback.py',
           ROOT/'training/revision_v21/executor.py',ROOT/'training/revision_v21/instrument.py',
           HERE/'completion_live.py',HERE/'tests/test_completion_live.py',HERE/'completion_layout.py',
           HERE/'completion_port.py',HERE/'completion_client.py',HERE/'release_client.py',HERE/'parent_space.py',
           HERE/'joint.py',HERE/'joint_audit.py',HERE/'events.py',HERE/'temporal_validation.py',
           HERE/'registry.py',HERE/'release_ledger.py',HERE/'release_rollin.py',HERE/'release_replay.py',
           HERE/'reviewer.py',HERE/'clearance_replay.py',HERE/'entry_replay.py',*roll.instruments.sources(),
           *port.client.runtime_files(),*roll.motor.runtime_files()]
    publish(AUTH,dict(sources=hashes(paths),models=models,role=cfg['role'],created=time.time_ns(),
             reviewer=judge,training=False,external=False,promotion=False,confirmation=False,routing=False))


def jobs():
    a=load(AUTH)
    verify(ROOT,a['sources'])
    certified()
    slots=load(SCHEDULE)
    rows=slots['rows']
    cert=load(ledger.signed(CYCLE))
    check(a['role']=='actor_valid' and rows==assign(load(PLAN)) and slots['film']==film_slots(rows) and
          cert['bundle']==digest(serial(a['models'])) and cert['plan']==digest(PLAN)
          and cert['rows']==digest(serial(rows)),'Assignment mismatch')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,digest(serial(load(AUTH)['models'])),STORE,previous())


def worker(layout):
    check(layout in ('IO','OI'),'Unknown layout')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),workers() as (models,sensor):
        check({a:m.identity for a,m in models.items()}==load(AUTH)['models'],'Policy mismatch')
        roll.resource_check()
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,row in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Stop before lease')
            f=STORE/row['slot']
            claim(f,row,digest(AUTH))
            status=roll.execute(env,row,f,models[row['policy']],sensor)
            book.capture(f.name,status)
            print('SIGNED VALIDATION',layout,i+1,len(todo),flush=True)


def review(f,ready,judge):
    if not ready:return dict(packet=None,answer='u')
    frames=np.stack([camera(f/(a+'-'+v+'.png')) for a in ('start','settled')
                           for v in ('comparison','workspace')])
    answer=judge(frames)
    check(answer.instrument==load(AUTH)['reviewer'] and answer.pixels==digest(frames.tobytes()),
          'Different reviewer or packet')
    return dict(packet=answer.pixels,answer=answer.answer)


def lock():
    rows=jobs()
    if not ledger.locked(CYCLE).exists():recorder(rows).finish()
    book=ledger.authorize(CYCLE,previous(),use='screen')
    random.Random(23302).shuffle(rows)
    calls={}
    with reviewer.clean() as judge:
        for r in rows:
            f=STORE/r['slot']
            check(digest(f/'seal.json')==book.sources[f.name].payload,'Archive drift')
            verify(f,load(f/'seal.json'))
            calls[r['slot']]=review(f,load(f/'outcome.json')['status']=='withdrawn',judge)
    publish(BLIND,dict(calls=calls,head=book.head,authority=digest(AUTH),created=time.time_ns(),external=False))



@torch.inference_mode()
def same_input(models,frame,folder,m,log):
    # The sensor history for every state is already replayed independently by verify_trial.
    # Decode the unchanged backbone at that exact state without running a counterfactual clock.
    rows=log[log['stage']==2]
    if not len(rows):return 0
    observation=load(folder/'admission.json')['measurement']['parameters'][:6]
    estimate=tensor(predicted_frame(frame,observation,np.array(DEST,np.float32)))[None]
    start=int(np.flatnonzero(log['stage']==2)[0])
    for j,r in enumerate(rows):
        states=tensor(r['raw'][88:280].copy()).view(3,64)
        inv=tensor(robot(m['q'][start+j])[2])[None]
        pairs=[model.head(states[i:i+1],None,inv,estimate) for i,model in enumerate(models)]
        a,e=[torch.stack([v[t] for v in pairs]).mean(0).flatten().cpu().numpy() for t in (0,1)]
        check(np.array_equal(a,r['raw'][:64]) and (event(e[:3])==2)==(event(r['raw'][64:67])==2),
              'Isolated termination branch changed motion or veto')
    return len(rows)


def stopping(m,log,observed):
    place=np.flatnonzero(log['stage']==2)
    finished=[int(i) for i in place if not log[i]['reason']&(executor.ABORT|executor.LIMIT)
              and event(log[i]['raw'][64:67])==1]
    check(not finished or (len(finished)==1 and finished[0]==place[-1] and
          finished[0]<len(m['targets'])),'Multiple finishes')
    t=finished[0] if finished else None
    def height(i):return 1000*float(tip_pose(m['q'][i])[0][2])
    before=height(t) if t is not None else None
    closed=bool(t is not None and (observed is None or observed>t or
                m['q'][t,7:].sum(dtype=np.float64)<.045))
    return dict(issued_finish=t,closed_finish=closed,valid_finish=bool(t is not None and not closed
         and before>=90.),before_mm=before,after_mm=None if t is None else height(t+1),
         settled_mm=height(-1) if int((m['stage']==3).sum())==45 else None)


def reduce(row,base,info,m,log,call,compared):
    end=joint_audit.termination(info['status'])
    data=reduce_events(Scope(SKILLS,True),joint_audit.turns(m,info),m['q'],m['targets'],end,call['answer'])
    return dict(base,**call,**{k:row[k] for k in ('policy','group','layout','goal','pair')},
            events=data.pack(),lift=data.L.value is True,entry=data.A.value is True,
            request=data.D.value is True,opened=data.O.value is True,sustained=data.H.value is True,
            clear=data.W.value is True,win=data.Y.value is True,known=data.S.value is not None,
            finished=end=='withdrawn',reviewed=end=='withdrawn' and call['answer']!='u',
            abort=end in ('abort','expired'),motion=legacy.mechanism(m),compared=compared,
            **stopping(m,log,data.O.tick if data.O.value is True else None))


def counts(rows):
    return {k:sum(r[k] for r in rows) for k in ('win','entry','opened','clear','valid_finish',
                            'closed_finish','sustained','abort','finished')}


def summary(records):
    check(len({v['slot'] for v in records})==len(records)==126 and len({v['group'] for v in records})==3,
          'Wrong denominators')
    pairs={}
    for v in records:
        group=pairs.setdefault(v['pair'],{})
        check(v['policy'] in ARMS and v['policy'] not in group and
              (not v['valid_finish'] or v['opened'] and not v['closed_finish'] and v['before_mm']>=90.)
              and (not v['win'] or v['opened'] and v['clear'] and v['answer']=='s'),
              'Repeated arm or missing outcome')
        group[v['policy']]=v
    check(len(pairs)==42 and all(set(d)==set(ARMS) and
          len({(v['layout'],v['group'],tuple(v['goal'])) for v in d.values()})==1
          for d in pairs.values()),'Wrong counterpart')
    matched=[d for d in pairs.values() if all(v['entry'] for v in d.values())]
    allrows={k:[v[k] for v in pairs.values()] for k in ARMS}
    stats={k:{rack:legacy.totals([r for r in rows if r['layout']==rack]) for rack in ('IO','OI')}
           for k,rows in allrows.items()}
    mutual={a:counts([r[a] for r in matched]) for a in ARMS}
    totals={a:counts(rows) for a,rows in allrows.items()}
    minus={a:counts([r for r in rows if r['goal']==[-12,13]]) for a,rows in allrows.items()}
    changes={}
    for left,right in (('original','finish'),('original','feedback'),('finish','feedback')):
        def selected(x,y):
            return sorted(k for k,d in pairs.items() if d[x]['win'] and not d[y]['win'])
        changes[left+'_to_'+right]=dict(gains=selected(right,left),losses=selected(left,right))
    a,b=totals['original'],totals['feedback']
    criteria=dict(racks=all(r['screened'] for r in stats['feedback'].values()),matched=len(matched)>=24,
                  no_closed_finish=b['closed_finish']==0,finish=b['opened']>0 and
                  10*b['valid_finish']>=9*b['opened'],wins=b['win']>=a['win'],
                  mutual_finish=mutual['feedback']['valid_finish']>=mutual['original']['valid_finish'])
    return dict(stats=stats,totals=totals,mutual=mutual,matched=len(matched),minus_twelve=minus,
           changes=changes,criteria=criteria,allows_qualification=all(criteria.values()),
           **{k:sum(v[k] for v in records) for k in ('calls','hold','written','compared')})


def audit():
    rows=jobs()
    book=ledger.authorize(CYCLE,previous(),use='screen')
    blind=load(BLIND)
    check(blind['head']==book.head and blind['authority']==digest(AUTH) and set(blind['calls'])==set(book.slots),
          'Missing reviewer lock')
    fit.old.prepare()
    original,frame=fit.old.base.load_models()
    records=[]
    random.Random(23303).shuffle(rows)
    with workers() as (models,optical),reviewer.clean() as judge:
        check({k:v.identity for k,v in models.items()}==load(AUTH)['models'],'Policy drift')
        for r in rows:
            f=STORE/r['slot']
            check(digest(f/'seal.json')==book.sources[f.name].payload,'Source mismatch')
            verify(f,load(f/'seal.json'))
            a=replay.verify_trial(f,r,digest(AUTH),models[r['policy']],optical)
            info=load(f/'outcome.json')
            m=unpack(f/'motion.npz')
            log=np.fromfile(f/'motor.bin',executor.LOG)
            call=review(f,info['status']=='withdrawn',judge)
            check(call==blind['calls'][f.name],'Review mismatch')
            n=same_input(original,frame,f,m,log) if r['policy']=='finish' else 0
            records.append(reduce(r,a,info,m,log,call,n))
            print('VERIFIED',len(records),flush=True)
    publish(RESULT,dict(summary=summary(records),records=records,authority=digest(AUTH),blind=digest(BLIND),
                         head=book.head,external=False,promotion=False,confirmation=False,actor_qualified=False))


def main():
    op=sys.argv[1]
    if op=='register':register()
    elif op=='lock':lock()
    elif op=='audit':audit()
    else:
        try:worker(op)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)


if __name__=='__main__':main()
