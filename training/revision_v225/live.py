"""Signed matched evaluation of a release-only WAM in simulation. No optimizer in this process."""
import time,sys,os,traceback,random,shutil
import cv2
import numpy as np
from training.revision_v2.contracts import TICKS
from training.revision_v2.collect import lease
from training.revision_v2.sensors import pickup_frame
from training.revision_v2.handoff import arrival
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from training.revision_v22 import reviewer
from training.revision_v22.response import Logged
from training.revision_v22.contracts import Observation22
from training.revision_v22.journal import Journal
from training.revision_v22.events import SKILLS
from training.revision_v221b import screen as b
from .common import *
from . import fit,practice,ledger,port

PROTOCOL=ROOT/'plans/revision-v225-live.json'
ALLOCATION=REPORT/'live-schedule.json'
AUTHORITY=REPORT/'live-authority.json'
CYCLE2='v225-release'
RECORDS=BASE/'execution'
BLIND=BASE/'blind'
SINK=BASE/'external-only'
LOCK=REPORT/'live-lock.json'
RESULT=REPORT/'sensor-results.json'
SCORE=REPORT/'independent.json'
ROLE='intervention_test'
ENDS=('lift','arrival','withdrawal')
ARMS=(*port.ARMS,'cold')


def history():
    prior=practice.history()
    return (*prior,ledger.authorize(CYCLE,prior))


def roster():
    cfg=load(PROTOCOL)
    check(cfg['arms']==list(ARMS) and cfg['cycle']==CYCLE2 and cfg['attempts']==64
        and cfg['parents']==4 and cfg['practice']==digest(AUTH) and cfg['fit']==digest(fit.data.FIT_AUTH)
        and not any(cfg[k] for k in ('retrain','qualification','promotion','confirmation')),'Unauthorized scope')
    groups=practice.parents(4,cfg['seed'],CYCLE2,(SCHEDULE,))
    rng=random.Random(cfg['seed']+1)
    rows=[]
    for index,(jitter,group) in enumerate(groups):
        for layout in ('IO','OI'):
            order=list(ARMS)
            rng.shuffle(order)
            for arm in order:
                rows.append(dict(slot=digest(serial([CYCLE2,group,layout,arm])),group=group,jitter=jitter,
                   layout=layout,role=ROLE,mode='free',gap=None,arm=arm,draw=index))
    check(len(rows)==len({r['slot'] for r in rows})==64 and all('goal' not in r for r in rows),
          'Unexpected goal or count')
    return rows


def bind():
    check(not any(x.exists() for x in (port.BUNDLE,ALLOCATION,AUTHORITY,LOCK,RECORDS,RESULT,SCORE)),
          'Attempted second enrollment')
    trained=fit.checkpoints()
    cfg=load(PROTOCOL)
    draft=load(REPORT/'live-design.json')
    check(draft['plan']==digest(PROTOCOL) and draft['created']<trained['created'],'Late execution protocol')
    verify(ROOT,draft['sources'])
    weights=[fit.MODEL/(str(s)+'.pt') for s in load(fit.data.FIT_PLAN)['seeds']]
    motors=[b.BASELINE,fit.P1/'bundle.json']
    sources=hashes([*motors,*weights,fit.data.CHECKPOINT,fit.data.FIT_AUTH,PROTOCOL,REPORT/'live-design.json'])
    publish(port.BUNDLE,dict(weights=[str(f.relative_to(ROOT)) for f in weights],
            actor=str(b.BASELINE.parent.relative_to(ROOT)),p1=str(fit.P1.relative_to(ROOT)),
            files=sources,qualified=False,seating_fit=False,confirmation=False,scope='development release only'))
    rows=roster()
    ledger.allocate(CYCLE2,PROTOCOL,rows,digest(port.BUNDLE),history())
    publish(ALLOCATION,dict(rows=rows))
    sources.update(hashes([port.BUNDLE,ledger.signed(CYCLE2),ALLOCATION]))
    publish(AUTHORITY,dict(sources={**sources,**draft['sources']},reviewer=reviewer.verify_reviewer(),
            model=digest(port.BUNDLE),practice=digest(ROSTER),created=time.time_ns(),
            qualification=False,promotion=False,confirmation=False))


def jobs():
    note=load(AUTHORITY)
    verify(ROOT,note['sources'])
    check(note['reviewer']==reviewer.verify_reviewer() and note['model']==digest(port.BUNDLE)
          and note['practice']==digest(ROSTER) and load(ALLOCATION)['rows']==roster(),'Replaced inputs')
    return load(ALLOCATION)['rows']


def recorder(rows):
    return ledger.Recorder(CYCLE2,PROTOCOL,rows,digest(port.BUNDLE),RECORDS,history())


def observe(tr,base):
    n=len(tr.targets)
    past=np.asarray([*tr.initial,*tr.q[1:]][-5:],np.float32)
    prev=tr.env.rows[-1].copy() if n else tr.rest.copy()
    return Observation22(*tr.views,past,prev,n-base,tr.frames[-1]-base)


def selected(d,o):
    check(d['tick']==o.tick and d['observation']==o.key(),'Wrong sensor binding')
    k=d['selected']
    if k is None:
        check(d['skill'] in ('STOP','ABSTAIN'),'Motor action missing')
        return None
    j=0 if k<7 else k-6
    check(0<=k<9 and SKILLS[j]==d['skill'] and d['veto'][k] is None and
          d['scores'][k]>0 and k==port_pick(d),'Inconsistent selection')
    if j==0:
        intent=PANEL[k]
        check(d['intent']==[intent.x,intent.z],'Substituted public intent')
        if not d['resume']:
            from training.revision_v2.control_data import grasp_goal
            pos,axis=pickup_frame(o.workspace,o.wrist,o.history[-1])
            expected=grasp_goal(dict(tab_xyz=pos,tab_axis=axis),intent)
            check(np.array_equal(expected,d['goal']) and d['goal']==d['details']['intent'][k],
                  'Goal and winner disagree')
    else:
        from training.revision_v2.contracts import DEST
        check(d['intent'] is None and np.array_equal(np.array(DEST,np.float32),d['goal']),'Changed station')
    return j


def port_pick(d):
    from .inference import choose
    return choose(d['scores'],d['veto'])


def perform(tr,controller,arm,book):
    cold=arm=='cold'
    controller.start('world' if cold else arm)
    base=0
    ack=None
    last=None
    active=False
    visits=[]
    timing=[]
    cuts=[]
    tr.info.update(role=ROLE,bundle=controller.identity,assistance=0,engineered_control=False,
                   visits=visits,cuts=cuts,arm=arm,profiling_ns=timing)
    while True:
        tick=len(tr.targets)
        o=observe(tr,base)
        before=time.perf_counter_ns()
        d=controller.decide(o,ack)
        decided=time.perf_counter_ns()
        j=selected(d,o)
        book.append('decision',tick,d)
        if tick==0:
            xyz,axis=pickup_frame(o.workspace,o.wrist,o.history[-1])
            tr.local=dict(tab_xyz=xyz,tab_axis=axis)
            if j==0:
                tr.goal=PANEL[d['selected']]
                tr.intent()
            else:
                publish(tr.folder/'command.json',dict(source='actor',goal=None,
                   local={k:np.asarray(v).tolist() for k,v in tr.local.items()}))
        if j is None:
            return 'withdrawn' if d['skill']=='STOP' and last==2 and not active else 'abstain'
        if not d['resume']:
            if any(r['skill']==j for r in visits):
                # In particular a cold cut does not replenish the physical attempt budget.
                book.append('veto',tick,dict(reason='already_invoked'))
                return 'abstain'
            if active:
                check(last!=j and o.exposure==o.tick,'Invalid switch')
                tr.boundary(ENDS[last])
                visits[-1].update(end=tick,exit='switch')
            if j==2:
                check(arrival(o.wrist,o.history[-1]) is True,'Missing measured station entry')
                tr.info['arrived']=True
            tr.stage=j
            visits.append(dict(skill=j,start=tick,goal=d['goal']))
            active=True
            last=j
        else:
            check(active and last==j and visits[-1]['goal']==d['goal'],'Replaced invocation')
        ready=time.perf_counter_ns()
        proposal=controller.decode(digest(serial(d)))
        decoded=time.perf_counter_ns()
        book.append('proposal',tick,proposal)
        guard=proposal['guard']
        if guard['veto']:
            visits[-1].update(end=tick,exit='abort')
            return 'abort_'+ENDS[j]
        launch=time.perf_counter_ns()
        tr.step(np.array(proposal['target'],np.float32))
        ack=tr.env.rows[-1].copy()
        book.append('applied',tick,dict(target=ack.tolist(),q=tr.q[-1].tolist()))
        timing.append([o.exposure==o.tick,decided-before,ready-decided,decoded-ready,launch-decoded,time.perf_counter_ns()-launch])
        if guard['event']==1:
            tr.boundary(ENDS[j])
            active=False
            visits[-1].update(end=tick+1,exit='finish')
            if cold and j!=2:
                cut=observe(tr,base)
                controller.interrupt(cut,ack)
                cuts.append(tick+1)
                book.append('cold',tick+1,dict(key=cut.key()))
                base=tick+1
                ack=None
        if len(tr.targets)>=sum(TICKS):
            return 'timeout_'+ENDS[j]


def execute(env,r,folder,controller):
    tr=b.Trace(Logged(env),folder,env.prepare(r),'actor',native=True)
    book=Journal(folder/'decisions.jsonl',controller.identity)
    with (folder/'readback.bin').open('xb',buffering=0) as tr.actual:
        try:status=perform(tr,controller,r['arm'],book)
        finally:book.close()
        tr.info['head']=book.head
        tr.finish(status)
    check(len(tr.targets)==len(tr.env.rows),'Missing actuator receipt')
    return status


def worker(layout):
    check(layout in ('IO','OI'),'Unknown fixture')
    rows=jobs()
    reg=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in reg.book.sources]
    if not todo:return
    b.roll.resource_check()
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),port.client() as model,reviewer.clean() as judge:
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v221.candidate_b import make
        env=make(layout)
        for r in todo:
            check(host_available()>=5000 and shutil.disk_usage(BASE).free>15_000_000_000,'Pause before lease')
            k=r['slot']
            f=RECORDS/k
            claim(f,r,digest(AUTHORITY))
            status=execute(env,r,f,model)
            reg.capture(k,status)
            blind=b.read_rgb(f,status,judge)
            note=BLIND/(k+'.json')
            publish(note,dict(blind,slot=k,seal=digest(f/'seal.json'),time=time.time_ns()))
            if status=='withdrawn':
                publish(SINK/note.name,dict(env.audit_only(),blind=digest(note),seal=digest(f/'seal.json')))
            print('SIGNED',layout,len(reg.records),len(rows),flush=True)


def close():
    rows=jobs()
    if not ledger.locked(CYCLE2).exists():recorder(rows).finish()
    b2=ledger.authorize(CYCLE2,history())
    ledger.permit(b2,ROLE,'screen',[r['slot'] for r in rows])
    items={}
    for r in rows:
        k=r['slot']
        f=RECORDS/k
        note=BLIND/(k+'.json')
        check(consumed(f,r,digest(AUTHORITY)) and b2.sources[k].payload==load(note)['seal']==digest(f/'seal.json')
             and b2.sources[k].finished<load(note)['time'],'Trial or review missing')
        items[k]=digest(note)
    publish(LOCK,dict(head=b2.head,rows=items,authority=digest(AUTHORITY),time=time.time_ns()))


if __name__=='__main__':
    op=sys.argv[1]
    if op=='bind':bind()
    elif op=='close':close()
    else:
        try:worker(op)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
