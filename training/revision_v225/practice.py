"""Trusted-host acquisition for the release task only. No scoring interface in practice."""
import os, random, shutil, time, sys, traceback
import cv2
import numpy as np
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from training.revision_v2.contracts import PickupV2
from training.revision_v2.collect import lease
from training.revision_v21 import executor
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from training.revision_v22.response import Logged
from training.revision_v221b import screen as b
from training.revision_v224 import collect as last,space
from .common import *
from . import ledger


def history():
    prior=last.history()
    return (*prior,last.ledger.authorize(last.CYCLE,prior,use='screen'))


def parents(n,seed,cycle,extra=()):
    p=space.p
    early,later,paths=space.history()
    used=p.roll.calibrate.previous()
    for path in (p.roll.calibrate.LEDGER,p.roll.entry.SCHEDULE,p.roll.joint.SCHEDULE,
            p.roll.d.demo_support.SCHEDULE,p.roll.d.SCHEDULE,*p.OLD,*paths,last.roles.ARCHIVE,last.SCHEDULE,*extra):
        used.update(tuple(r['jitter']) for r in load(path)['rows'])
    recent={tuple(r['jitter']) for path in (last.SCHEDULE,*extra) for r in load(path)['rows']}
    held=np.concatenate([later,np.rint(np.array(sorted(recent))*p.SCALE).astype(np.int64)])
    rng=random.Random(seed)
    out=[]
    for _ in range(100000):
        tick=np.array([rng.randint(-v,v) for v in (50000,60000,59000)])
        x=(tick/p.SCALE).tolist()
        if tuple(x) in used or not p.separated(tick,early) or np.any(abs(held-tick).max(1)<p.DIST):continue
        held=np.vstack([held,tick])
        out.append((x,digest(serial([cycle,x]))))
        if len(out)==n:return out
    raise ValueError('Exhausted parent domain')


def schedule():
    c=load(PLAN)
    check(c['cycle']==CYCLE and c['menu']==[[a.x,a.z] for a in PANEL] and c['design']==digest(DESIGN)
          and c['inventory']==digest(REPORT/'INVENTORY.md') and c['bundle']==b.identity()
          and c['actor']==digest(b.ACTORS) and c['base']==digest(b.BASELINE)
          and not any(c[k] for k in ('confirmation','seating_fit','privileged','deployment')),'Scope drift')
    data=iter(parents(c['groups'],c['seed'],CYCLE))
    rng=random.Random(c['seed']+1)
    rows=[]
    for role,count,ids in c['partitions']:
        for draw in range(count):
            jitter,key=next(data)
            for layout in (['tray'] if role=='A_fit' else ['IO','OI']):
                indices=list(ids)
                rng.shuffle(indices)
                for ix in indices:
                    goal=c['menu'][ix]
                    slot=digest(serial([key,layout,goal]))
                    rows.append(dict(slot=slot,role=role,jitter=jitter,group=key,draw=draw,
                        mode='free',gap=None,layout=layout,arm='P1',goal=goal))
    check(len(rows)==c['slots']==154 and len({r['group'] for r in rows})==15,'Wrong cohort')
    return rows


@contextmanager
def motor():
    with TemporaryDirectory(prefix='rw225-') as tmp:
        actor=executor.isolated(Path(tmp),digest(b.ACTORS))
        try:yield actor
        finally:actor.close()


def register():
    check(not any(k.exists() for k in [SCHEDULE,AUTH,STORE,ROSTER,ledger.signed(CYCLE)]),'No replacement')
    rows=schedule()
    c=load(PLAN)
    prior=history()
    check(len(prior)==21,'Missing ledger history')
    a=load(b.AUTH)
    verify(ROOT,a['sources'])
    files=[ROOT/'REVISEWAM_2_2_2_PROTOCOL.md',PLAN,REPORT/'INVENTORY.md',HERE/'practice.py',
        HERE/'common.py',HERE/'ledger.py',last.HERE/'collect.py',last.HERE/'ledger.py',last.HERE/'space.py',
        b.AUTH,last.ledger.locked(last.CYCLE),last.SCHEDULE,last.REPORT/'verification.json']
    ledger.allocate(CYCLE,PLAN,rows,c['bundle'],prior)
    publish(SCHEDULE,dict(rows=rows))
    sources={**a['sources'],**hashes([*files,SCHEDULE,ledger.signed(CYCLE)])}
    publish(AUTH,dict(sources=sources,actor=c['actor'],bundle=c['bundle'],created=time.time_ns(),
                      privileged=False,reviewer=False,task_credit=False,training_roles=['A_fit','B_old_fit','route_fit']))
    print('Registered',len(rows),flush=True)


def jobs():
    a=load(AUTH)
    verify(ROOT,a['sources'])
    rows=load(SCHEDULE)['rows']
    check(a['bundle']==b.identity() and rows==schedule(),'Changed schedule')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['bundle'],STORE,history())


class EndPickup(Exception):pass


class Upstream:
    def __init__(self,actor):
        self.actor=actor
        self.identity=actor.identity

    def predict(self,p,pixel,arm):
        if p.stage==2:raise EndPickup()
        return self.actor.predict(p,pixel,arm)


def execute(env,r,f,actor):
    tr=b.Trace(Logged(env),f,env.prepare(r),'actor')
    tr.info.update(role=r['role'],bundle=load(AUTH)['bundle'])
    with (f/'readback.bin').open('xb',buffering=0) as tr.actual:
        try:
            policy=Upstream(actor) if r['role']=='A_fit' else actor
            status=executor.execute(tr,PickupV2(*r['goal']),policy,'P1')
        except EndPickup:
            check(r['role']=='A_fit' and tr.info['arrived'] is True,'Ineligible handoff')
            status='pickup_only'
        tr.finish(status)
    check(len(tr.targets)==len(tr.env.rows),'Unverified writes')
    return status


def run(layout):
    check(layout in ('tray','IO','OI'),'Wrong layout')
    rows=jobs()
    reg=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in reg.book.sources]
    if not todo:return
    b.roll.resource_check()
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),motor() as actor:
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
             kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        if layout=='tray':from sim.revisewam_v2.preparation import make
        else:from sim.revisewam_v221.candidate_b import make
        env=make(layout)
        for r in todo:
            check(host_available()>=5000 and shutil.disk_usage(BASE).free>15_000_000_000,'Pause before lease')
            f=STORE/r['slot']
            claim(f,r,digest(AUTH))
            status=execute(env,r,f,actor)
            reg.capture(r['slot'],status)
            print('SIGNED',layout,len(reg.records),len(rows),flush=True)


def book():
    return ledger.authorize(CYCLE,history())


def close():
    rows=jobs()
    if not ledger.locked(CYCLE).exists():recorder(rows).finish()
    registry=book()
    for r in rows:
        f=STORE/r['slot']
        check(consumed(f,r,digest(AUTH)) and registry.sources[r['slot']].payload==digest(f/'seal.json'),'Missing record')
    publish(ROSTER,dict(authority=digest(AUTH),head=registry.head,created=time.time_ns(),size=len(rows)))


if __name__=='__main__':
    op=sys.argv[1]
    if op=='register':register()
    elif op=='close':close()
    else:
        try:run(op)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
