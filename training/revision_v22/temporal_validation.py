"""Fresh unassisted motor comparison. No instructor enters the actuator path or reviewer."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import sys
import os
import time
import random
import shutil
import traceback
import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v2.replay import camera,unpack
from training.revision_v21.journal import claim
from training.revision_v21.recovery import host_available
from . import release_rollin as roll,release_ledger as ledger,release_replay as replay
from . import temporal_refit as fit,learner_coverage as coverage,reviewer,joint,joint_audit
from .events import reduce_events,Scope,SKILLS
from .contracts import ROOT,HERE,DESIGN,PANEL,OUT,digest,load,serial,verify,check,publish,hashes

PLAN=ROOT/'plans/revision-v22-temporal-validation.json'
CYCLE='temporal-validation'
STORE=OUT/CYCLE
REPORT=fit.o.REPORT
SCHEDULE=REPORT/'validation-assignments.json'
AUTH=REPORT/'validation-authority.json'
BLIND=REPORT/'validation-blind.json'
RESULT=REPORT/'validation-result.json'
ARMS=('parent','temporal')


def previous():
    prior=coverage.previous()
    return (*prior,ledger.authorize(coverage.CYCLE,prior))


def assign(cfg):
    check(cfg['role']=='actor_valid' and cfg['parents']==3 and cfg['trials']==84 and
          tuple(cfg['arms'])==ARMS,'Wrong population')
    s=coverage.s
    earlier=(roll.SCHEDULE,s.old.valid.SCHEDULE,s.old.q.SCHEDULE,s.old.paired.SCHEDULE,s.old.SCHEDULE,
             s.SCHEDULE,coverage.demo.test.SCHEDULE,coverage.demo.SCHEDULE,coverage.SCHEDULE)
    rows=[]
    rng=random.Random(cfg['seed']+1)
    for jitter,group in roll.new_groups(cfg['seed'],3,earlier):
        for layout in ('IO','OI'):
            actions=[(a,[g.x,g.z]) for a in ARMS for g in PANEL]
            rng.shuffle(actions)
            for arm,goal in actions:
                pair=digest(serial([CYCLE,group,layout,goal]))
                rows.append(dict(slot=digest(serial([pair,arm])),group=group,jitter=jitter,pair=pair,
                     mode='flat2',gap=16,layout=layout,goal=goal,role='actor_valid',policy=arm,arm='both'))
    check(len({r['slot'] for r in rows})==84 and set(Counter(r['pair'] for r in rows).values())=={2},
          'Incomplete pairs')
    return rows


def check_export():
    fit.check_source()
    proof=load(fit.PARITY)
    export=load(fit.RESULT)
    verify(fit.STORE,export['weights'])
    check(proof['authority']==export['authority']==digest(fit.AUTH) and proof['refit']==digest(fit.RESULT) and
          proof['max_error']<=.000002 and len(proof['records'])==93 and
          sum(v['n'] for v in proof['records'])==20799 and export['passed'] and
          load(fit.risk.RESULT)['summary']['permits_refit'],'Unverified jaw policy')


@contextmanager
def workers():
    with roll.bank(*coverage.s.old.components()) as (parent,optical),fit.isolated() as actor:
        check(parent.identity==load(coverage.s.old.AUTH)['actor'] and
              actor.identity==load(fit.PARITY)['worker'],'Different actor version')
        yield dict(parent=parent,temporal=joint.Actors(parent.transit,actor)),optical


def register():
    cfg=load(PLAN)
    check(not AUTH.exists() and not STORE.exists() and cfg['design']==digest(DESIGN)
          and not any(cfg[k] for k in ('external','promotion','confirmation','training')),'Invalid authorization')
    check_export()
    coverage.jobs()
    rows=assign(cfg)
    with workers() as (models,_):identities={k:v.identity for k,v in models.items()}
    instrument=reviewer.verify_reviewer()
    check(len(set(identities.values()))==2,'Identical workers')
    ledger.allocate(CYCLE,PLAN,rows,digest(serial(identities)),previous())
    publish(SCHEDULE,dict(rows=rows))
    files=[PLAN,DESIGN,SCHEDULE,fit.AUTH,fit.RESULT,fit.PARITY,coverage.AUTH,coverage.RESULT,
           ledger.signed(CYCLE),ledger.locked(coverage.CYCLE),fit.STORE/'bundle.json',reviewer.FREEZE,
           ROOT/'plans/revision-v22-placement-validation.json',HERE/'temporal_validation.py',
           HERE/'tests/test_temporal_validation.py',HERE/'release_replay.py',HERE/'release_ledger.py',
           HERE/'release_rollin.py',HERE/'joint.py',HERE/'joint_audit.py',HERE/'events.py',
           HERE/'reviewer.py',HERE/'temporal_client.py',*fit.client.runtime_files()]
    publish(AUTH,dict(sources=hashes(files),models=identities,reviewer=instrument,role='actor_valid',
            created=time.time_ns(),promotion=False,external=False,confirmation=False,training=False))


def jobs():
    a=load(AUTH)
    verify(ROOT,a['sources'])
    coverage.jobs()
    check_export()
    rows=load(SCHEDULE)['rows']
    check(a['role']=='actor_valid' and rows==assign(load(PLAN))
          and digest(serial(rows))==load(ledger.signed(CYCLE))['rows'],'Invalid study')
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
    recorder(rows).finish()
    book=ledger.authorize(CYCLE,previous(),use='screen')
    random.Random(23105).shuffle(rows)
    calls={}
    with reviewer.clean() as judge:
        for r in rows:
            f=STORE/r['slot']
            check(digest(f/'seal.json')==book.sources[f.name].payload,'Archive drift')
            verify(f,load(f/'seal.json'))
            calls[r['slot']]=review(f,load(f/'outcome.json')['status']=='withdrawn',judge)
    publish(BLIND,dict(calls=calls,head=book.head,authority=digest(AUTH),created=time.time_ns(),external=False))


def mechanism(motion):
    ids=np.flatnonzero(motion['stage']==2)
    if len(ids)==0:return None
    check(np.all(np.diff(ids)==1),'Discontinuous invocation')
    gap=motion['q'][ids[0]:ids[-1]+2,7:].sum(1,dtype=np.float64)*1000.
    u=motion['targets'][ids,7:].sum(1,dtype=np.float64)*1000.
    full=np.flatnonzero(u>=45.)
    at=int(full[0]) if len(full) else len(u)
    inside=np.flatnonzero((u[:at]>=16.)&(u[:at]<45.))
    wide=[int(i) for i in inside if u[i]>=gap[i]+1. and gap[i+1]>=gap[i]+.25]
    return dict(first=at if len(full) else None,partial=bool(len(inside)),consequential=bool(wide),
                ticks=inside.tolist(),widening=wide,loss=bool(gap[:at+1].min()<16.),minimum=float(gap[:at+1].min()))


def totals(rows):
    def count(k):return sum(r[k] for r in rows)
    lift,entry,clear,wins,known,finished,reviewed,aborts=map(count,
           ('lift','entry','clear','win','known','finished','reviewed','abort'))
    n=len(rows)
    check(n==21 and len({r['group'] for r in rows})==3,'Wrong group count')
    passed=bool(lift>=.8*n and entry>=.75*lift and clear>=.8*entry and known>0 and
                wins>=.75*known and finished>0 and reviewed>=.85*finished and wins>=.24*n and aborts<=.2*n)
    return dict(n=n,lift=lift,entry=entry,request=count('request'),opened=count('opened'),
         clear=clear,wins=wins,known=known,finished=finished,reviewed=reviewed,aborts=aborts,
         screened=passed,status=dict(Counter(r['status'] for r in rows)),
         **{k:sum(bool(r['motion'] and r['motion'][k]) for r in rows)
              for k in ('partial','consequential','loss')},dips=sum(bool(r['events']['dips']) for r in rows))


def summary(records):
    check(len({r['slot'] for r in records})==len(records)==84,'Lost or repeated start')
    pairs={}
    for r in records:
        row=pairs.setdefault(r['pair'],{})
        check(r['policy'] in ARMS and r['policy'] not in row,'Repeated arm')
        row[r['policy']]=r
    check(len(pairs)==42 and len({r['group'] for r in records})==3,'Wrong pair count')
    for p in pairs.values():
        a,b=[p[k] for k in ARMS]
        check(all(a[k]==b[k] for k in ('group','layout','goal')),'Wrong counterpart')
    matched=[p for p in pairs.values() if all(x['entry'] and x['motion'] is not None for x in p.values())]
    def contrast(samples):
        return {a:{k:sum(p[a]['motion'][k] if k in ('partial','consequential','loss')
                     else p[a][k] for p in samples) for k in ('partial','consequential','loss','opened','clear')}
                for a in ARMS}
    changes=contrast(matched)
    bygroup={g:contrast([p for p in matched if p['parent']['group']==g])
             for g in sorted({r['group'] for r in records})}
    gains=sum(p['temporal']['win'] and not p['parent']['win'] for p in pairs.values())
    lost=sum(p['parent']['win'] and not p['temporal']['win'] for p in pairs.values())
    stats={a:{rack:totals([r for r in records if r['policy']==a and r['layout']==rack])
              for rack in ('IO','OI')} for a in ARMS}
    a,b=[changes[k] for k in ARMS]
    repeat=sum(m['temporal']['consequential']<m['parent']['consequential'] for m in bygroup.values())
    passes=bool(all(v['screened'] for v in stats['temporal'].values()) and gains>=lost and len(matched)>=24
          and b['partial']<a['partial'] and b['consequential']<a['consequential'] and repeat>=2 and
          b['opened']>=a['opened'] and b['clear']>=a['clear'])
    return dict(stats=stats,matched=len(matched),mechanism=changes,parents=bygroup,improved_groups=repeat,
             gains=gains,lost=lost,allows_qualification=passes,
             calls=sum(r['calls'] for r in records),writes=sum(r['written'] for r in records))


def audit():
    rows=jobs()
    book=ledger.authorize(CYCLE,previous(),use='screen')
    blind=load(BLIND)
    check(blind['head']==book.head and blind['authority']==digest(AUTH) and set(blind['calls'])==set(book.slots),
          'Missing locked feedback')
    cv2.setNumThreads(1)
    records=[]
    random.Random(23210).shuffle(rows)
    with workers() as (models,optical),reviewer.clean() as judge:
        check({k:v.identity for k,v in models.items()}==load(AUTH)['models'],'Policy drift')
        for r in rows:
            f=STORE/r['slot']
            check(digest(f/'seal.json')==book.sources[f.name].payload,'Different source')
            a=replay.verify_trial(f,r,digest(AUTH),models[r['policy']],optical)
            info=load(f/'outcome.json')
            m=unpack(f/'motion.npz')
            done=info['status']=='withdrawn'
            call=review(f,done,judge)
            check(call==blind['calls'][f.name],'Reviewer mismatch')
            end=joint_audit.termination(info['status'])
            event=reduce_events(Scope(SKILLS,True),joint_audit.turns(m,info),m['q'],m['targets'],end,call['answer'])
            records.append(dict(a,**call,policy=r['policy'],group=r['group'],layout=r['layout'],goal=r['goal'],
                    pair=r['pair'],events=event.pack(),lift=event.L.value is True,entry=event.A.value is True,
                    request=event.D.value is True,opened=event.O.value is True,motion=mechanism(m),
                    clear=event.W.value is True,win=event.Y.value is True,known=event.S.value is not None,
                    finished=done,reviewed=done and call['answer']!='u',abort=end in ('abort','expired')))
            print('VERIFIED',len(records),flush=True)
    publish(RESULT,dict(summary=summary(records),records=records,authority=digest(AUTH),blind=digest(BLIND),
                         head=book.head,external=False,promotion=False,confirmation=False,actor_qualified=False))


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='lock':lock()
    elif sys.argv[1]=='audit':audit()
    else:
        try:worker(sys.argv[1])
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)


if __name__=='__main__':main()
