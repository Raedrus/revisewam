"""Matched M2 actor_valid selection. No teacher, physical evaluator or online learning."""
from collections import Counter
from contextlib import ExitStack,contextmanager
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
from training.revision_v2.replay import unpack,camera
from training.revision_v21.journal import consumed,claim
from training.revision_v21.recovery import host_available
from . import release_rollin as roll,release_replay as replay,release_ledger as ledger
from . import release_client as client,reviewer,joint,joint_audit
from .events import reduce_events,Scope,SKILLS
from .contracts import ROOT,HERE,DESIGN,PANEL,OUT,check,load,digest,hashes,serial,verify,publish

PLAN=ROOT/'plans/revision-v22-placement-validation.json'
CYCLE='place-validation'
REPORT=roll.REPORT
STORE=OUT/'release-validation'
SCHEDULE=REPORT/'actor-valid-assignments.json'
AUTH=REPORT/'actor-valid-authority.json'
VERDICT=REPORT/'actor-valid-result.json'
FIT=REPORT/'correction-fit.json'
WEIGHTS=OUT/'release-refit'
ARMS=('extra_demo','corrected')


def previous():
    first=ledger.authorize(roll.signed.CYCLE)
    second=ledger.authorize(roll.CYCLE,(first,))
    check(first.head==load(roll.CONTEXT)['head'] and second.head==load(replay.RESULT)['head'],
          'Changed fit history')
    return first,second


def allocate(cfg):
    check(cfg['parents']==3 and cfg['role']=='actor_valid' and cfg['trials']==84 and
          tuple(cfg['arms'])==ARMS,'Unknown development protocol')
    rows=[]
    rng=random.Random(cfg['seed']+1)
    for jitter,group in roll.new_groups(cfg['seed'],3,(roll.SCHEDULE,)):
        for layout in ('IO','OI'):
            actions=[(a,[g.x,g.z]) for a in ARMS for g in PANEL]
            rng.shuffle(actions)
            for a,goal in actions:
                pair=digest(serial([group,layout,goal]))
                rows.append(dict(slot=digest(serial([pair,a])),group=group,jitter=jitter,layout=layout,
                    mode='flat2',gap=16,goal=goal,role='actor_valid',arm='both',policy=a,pair=pair))
    check(len({r['slot'] for r in rows})==84 and set(Counter(r['pair'] for r in rows).values())=={2},
          'Incomplete comparison')
    return rows


@contextmanager
def workers():
    data=load(FIT)
    verify(ROOT,load(REPORT/'correction-authority.json')['sources'])
    check(data['prerequisites'] and data['authority']==digest(REPORT/'correction-authority.json')
          and data['inputs']==digest(REPORT/'correction-support.json') and not data['promotion'],
          'Not ready for development')
    models={}
    with ExitStack() as stack:
        upstream=stack.enter_context(roll.client())
        check(upstream.identity==load(roll.entry.AUTH)['actors']['arrival'],'Changed upstream actor')
        for a in ARMS:
            root=Path(stack.enter_context(TemporaryDirectory(prefix='place-validation-')))
            module=client.ReleaseClient(root,WEIGHTS/a,data['summary'][a]['weights'],
                                        load(roll.CONTEXT)['context']['model'])
            stack.callback(module.close)
            models[a]=joint.Actors(upstream,module)
        optical=stack.enter_context(roll.instruments.isolated(motor=load(roll.WEIGHTS),
                         calibration=load(roll.calibrate.RESULT)['radius']))
        yield models,optical


def register():
    cfg=load(PLAN)
    check(not AUTH.exists() and not STORE.exists() and cfg['design']==digest(DESIGN) and
          not any(cfg[k] for k in ('external','promotion','confirmation','training')),'Invalid selection')
    prior=previous()
    joint.verify_plan()
    rows=allocate(cfg)
    with workers() as (models,_):
        ids={a:m.identity for a,m in models.items()}
    ledger.allocate(CYCLE,PLAN,rows,digest(serial(ids)),prior)
    publish(SCHEDULE,dict(rows=rows))
    files=[PLAN,DESIGN,SCHEDULE,FIT,roll.CONTEXT,roll.AUTH,replay.RESULT,ledger.signed(CYCLE),
           ledger.locked(roll.CYCLE),HERE/'release_valid.py',HERE/'tests/test_release_valid.py',
           HERE/'release_replay.py',HERE/'release_rollin.py',HERE/'release_ledger.py',HERE/'joint_audit.py',
           HERE/'events.py',HERE/'reviewer.py',reviewer.FREEZE,*client.runtime_files()]
    publish(AUTH,dict(sources=hashes(files),models=ids,reviewer=reviewer.verify_reviewer(),
            role='actor_valid',time_ns=time.time_ns(),promotion=False,external=False,confirmation=False))


def jobs():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    verify(ROOT,load(roll.AUTH)['sources'])
    rows=load(SCHEDULE)['rows']
    check(rows==allocate(load(PLAN)) and auth['role']=='actor_valid','Validation changed')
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
            print('SIGNED VALIDATION',layout,i+1,len(todo),status,flush=True)


def summarize(records):
    check(len(records)==len({r['slot'] for r in records})==84 and len({r['group'] for r in records})==3,
          'Missing starts')
    stats={}
    qualified=[]
    pairs={}
    for r in records:
        m=pairs.setdefault(r['pair'],{})
        check(r['policy'] not in m and r['policy'] in ARMS,'Duplicate pair arm')
        m[r['policy']]=int(r['win'])
    check(len(pairs)==42 and all(len(p)==2 for p in pairs.values()),'Missing counter-arm')
    for arm in ARMS:
        metrics={}
        for layout in ('IO','OI'):
            sub=[r for r in records if r['policy']==arm and r['layout']==layout]
            for group in {r['group'] for r in records}:
                check({tuple(r['goal']) for r in sub if r['group']==group}=={(g.x,g.z) for g in PANEL},
                      'Missing command')
            n=len(sub)
            def count(k):return sum(r[k] for r in sub)
            lift,entry,clear,wins,known,finished,reviewed,aborts=map(count,
                    ('lift','entry','clear','win','known','finished','reviewed','abort'))
            passed=(n==21 and lift>=.8*n and entry>=.75*lift and clear>=.8*entry and known>0 and
                    wins>=.75*known and finished>0 and reviewed>=.85*finished and wins>=.24*n and aborts<=.2*n)
            metrics[layout]=dict(n=n,lift=lift,entry=entry,request=count('request'),opened=count('opened'),
                       clear=clear,wins=wins,known=known,finished=finished,reviewed=reviewed,aborts=aborts,
                       screened=passed,status=dict(Counter(r['status'] for r in sub)))
        stats[arm]=metrics
        if all(v['screened'] for v in metrics.values()):
            qualified.append((sum(v['wins'] for v in metrics.values()),arm=='extra_demo',arm))
    return dict(stats=stats,candidate=max(qualified)[-1] if qualified else None,
                corrected_wins=sum(p['corrected']>p['extra_demo'] for p in pairs.values()),
                corrected_losses=sum(p['corrected']<p['extra_demo'] for p in pairs.values()))


def audit():
    rows=jobs()
    book=ledger.authorize(CYCLE,previous(),use='screen')
    cv2.setNumThreads(1)
    records=[]
    random.Random(2154).shuffle(rows)
    with workers() as (models,optical),reviewer.clean() as judge:
        check({a:m.identity for a,m in models.items()}==load(AUTH)['models'],'Actor changed')
        for r in rows:
            f=STORE/r['slot']
            check(digest(f/'seal.json')==book.sources[f.name].payload,'Changed source')
            a=replay.verify_trial(f,r,digest(AUTH),models[r['policy']],optical)
            info=load(f/'outcome.json')
            m=unpack(f/'motion.npz')
            done=info['status']=='withdrawn'
            answer,packet='u',None
            if done:
                views=np.stack([camera(f/(t+'-'+k+'.png')) for t in ('start','settled')
                                for k in ('comparison','workspace')])
                result=judge(views)
                check(result.instrument==load(AUTH)['reviewer'],'Different reviewer')
                answer,packet=result.answer,result.pixels
            end=joint_audit.termination(info['status'])
            event=reduce_events(Scope(SKILLS,True),joint_audit.turns(m,info),m['q'],m['targets'],end,answer)
            records.append(dict(a,policy=r['policy'],group=r['group'],layout=r['layout'],goal=r['goal'],
                         pair=r['pair'],packet=packet,answer=answer,events=event.pack(),lift=event.L.value is True,
                         entry=event.A.value is True,request=event.D.value is True,opened=event.O.value is True,
                         clear=event.W.value is True,win=event.Y.value is True,known=event.S.value is not None,
                         finished=done,reviewed=done and answer!='u',abort=end in ('abort','expired')))
            print('VERIFIED',len(records),flush=True)
    result=summarize(records)
    publish(VERDICT,dict(result,records=records,authority=digest(AUTH),head=book.head,
                          promotion=False,confirmation=False,actor_qualified=False))
    print(result)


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
