"""One prospectively registered comparison of the old and empirical hand distributions."""
import os,time,sys,traceback,shutil,random
from unittest.mock import patch
import cv2
from training.revision_v2.collect import lease
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from training.revision_v22 import reviewer
from training.revision_v225 import live,stream,practice,ledger,recovery
from . import port
from .common import *


def history():
    prior=stream.history(stream.TEST)
    return (*prior,ledger.authorize(stream.TEST,prior))


def schedule():
    cfg=load(PLAN)
    check(cfg['methods']==list(port.ARMS) and cfg['parents']==4 and cfg['starts']==32 and
          not any(cfg[k] for k in ('privileged','seating_fit','promotion','confirmation')),'Scope error')
    parents=practice.parents(cfg['parents'],cfg['seed'],CYCLE,(practice.SCHEDULE,live.ALLOCATION,
           stream.assignments(stream.FIT),stream.assignments(stream.TEST)))
    rng=random.Random(cfg['seed']+1)
    rows=[]
    for i,(jitter,key) in enumerate(parents):
        for fixture in ('IO','OI'):
            choices=list(port.ARMS)
            rng.shuffle(choices)
            for arm in choices:
                rows.append(dict(slot=digest(serial([CYCLE,key,fixture,arm])),group=key,arm=arm,draw=i,
                    layout=fixture,jitter=jitter,role='intervention_test',mode='free',gap=None))
    return rows


def bind():
    check(not any(p.exists() for p in (REGISTER,SCHEDULE,STORE,LOCK,RESULT,SCORE,ledger.signed(CYCLE))),
          'Previous enrollment')
    verify(ROOT,load(AUTH)['sources'])
    rows=schedule()
    check(load(BUNDLE)['memory']==digest(MEMORY) and load(BUNDLE)['scope']==digest(AUTH),'Different artifact')
    ledger.allocate(CYCLE,PLAN,rows,digest(BUNDLE),history())
    publish(SCHEDULE,dict(rows=rows))
    paths=[BUNDLE,MEMORY,AUTH,SCHEDULE,PLAN,ledger.signed(CYCLE)]
    publish(REGISTER,dict(created=time.time_ns(),model=digest(BUNDLE),sources=hashes(paths),
                          reviewer=reviewer.verify_reviewer(),confirmation=False,promotion=False))


def jobs():
    verify(ROOT,load(AUTH)['sources'])
    check(load(AUTH)['plan']==digest(PLAN) and load(REGISTER)['reviewer']==reviewer.verify_reviewer(),
          'Changed sensor or plan')
    verify(ROOT,load(REGISTER)['sources'])
    rows=load(SCHEDULE)['rows']
    check(schedule()==rows,'Schedule drift')
    recovery.verify_recovery()
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,digest(BUNDLE),STORE,history())


def run(layout):
    check(layout in ('IO','OI'),'Unknown task')
    rows=jobs()
    records=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in records.book.sources]
    if not todo:return
    live.b.roll.resource_check()
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),port.client() as agent,reviewer.clean() as judge,patch.object(live,'Logged',recovery.FloatReadback):
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v221.candidate_b import make
        env=make(layout)
        for r in todo:
            check(host_available()>=5000 and min(shutil.disk_usage(BASE).free,shutil.disk_usage(STORE).free)
                  >15_000_000_000,'Pause before lease')
            k=r['slot']
            f=STORE/k
            claim(f,r,digest(REGISTER))
            status=live.execute(env,r,f,agent)
            records.capture(k,status)
            call=live.b.read_rgb(f,status,judge)
            note=BLIND/(k+'.json')
            publish(note,dict(call,slot=k,seal=digest(f/'seal.json'),time=time.time_ns()))
            if status=='withdrawn':
                publish(SINK/note.name,dict(env.audit_only(),blind=digest(note),seal=digest(f/'seal.json')))
            print('SIGNED',layout,len(records.records),len(rows),flush=True)


def close():
    rows=jobs()
    if not ledger.locked(CYCLE).exists():recorder(rows).finish()
    book=ledger.authorize(CYCLE,history())
    ledger.permit(book,'intervention_test','screen',list(book.slots))
    notes={}
    for r in rows:
        k=r['slot']
        f=STORE/k
        file=BLIND/(k+'.json')
        check(consumed(f,r,digest(REGISTER)) and book.sources[k].payload==load(file)['seal']==digest(f/'seal.json')
              and book.sources[k].finished<load(file)['time'],'Unsealed trial or reviewer')
        notes[k]=digest(file)
    publish(LOCK,dict(rows=notes,authority=digest(REGISTER),head=book.head,time=time.time_ns()))


if __name__=='__main__':
    op=sys.argv[1]
    if op=='bind':bind()
    elif op=='close':close()
    else:
        try:run(op)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
