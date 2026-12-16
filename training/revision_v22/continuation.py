"""Sensor-only M2 teaching suffixes after an actual learned release proposal."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import time
import random
import os
import sys
import shutil
import traceback
import numpy as np
import cv2
from training.revision_v2.collect import lease
from training.revision_v2.policy import pack
from training.revision_v2.replay import unpack,camera
from training.revision_v2.sensors import images,pickup_frame,tip_pose
from training.revision_v21 import executor,opening,instrument
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from . import coord_practice as past,parent_space as space,release_rollin as roll,release_ledger as ledger
from . import joint,entry_replay,clearance_replay as prefix,reviewer
from .response import End,Logged
from .continuation_teacher import Continuation
from .contracts import ROOT,HERE,DESIGN,OUT,PANEL,PickupV2,digest,load,publish,verify,hashes,serial,check

CYCLE='release-continuation'
PLAN=ROOT/'plans/revision-v22-release-continuation.json'
REPORT=ROOT/'reports/revision-v22-continuation-20261215'
AUTH=REPORT/'practice-authority.json'
SCHEDULE=REPORT/'practice-assignments.json'
BLIND=REPORT/'practice-blind.json'
RESULT=REPORT/'practice-result.json'
STORE=OUT/CYCLE
CONDITIONS={'prompt':0,'delayed':36}
SUPERVISION=np.dtype([('tick','<i4'),('phase','S20'),('event','i1'),('motion','?'),('desired','<f4',(9,))])


def previous():
    b=space.previous()
    return (*b,ledger.authorize(past.CYCLE,b))


def assign(cfg):
    check(cfg['role']=='actor_rollin_fit' and cfg['trials']==112 and cfg['parents']==4
          and tuple(cfg['conditions'])==tuple(CONDITIONS) and cfg['delay']==36,'Different scope')
    rng=random.Random(cfg['seed']+1)
    rows=[]
    for jitter,g in space.draw(cfg['seed'],4,(past.SCHEDULE,)):
        for layout in ('IO','OI'):
            arms=[([goal.x,goal.z],a) for goal in PANEL for a in CONDITIONS]
            rng.shuffle(arms)
            for goal,arm in arms:
                pair=digest(serial([CYCLE,g,layout,goal]))
                rows.append(dict(group=g,pair=pair,slot=digest(serial([pair,arm])),role=cfg['role'],
                     jitter=jitter,layout=layout,arm='both',goal=goal,mode='flat2',gap=16,condition=arm))
    check(len({r['slot'] for r in rows})==112 and set(Counter(r['pair'] for r in rows).values())=={2},
          'Lost assignment')
    return rows


def register():
    cfg=load(PLAN)
    prior=load(past.REPORT/'verification.json')
    verify(ROOT,prior['artifacts'])
    check(not prior['summary']['fit']['allows_refit'] and not prior['promotion'] and
          cfg['design']==digest(DESIGN) and not any(cfg[k] for k in
          ('training','external','promotion','confirmation','live_selection')) and
          not any(p.exists() for p in (STORE,AUTH,SCHEDULE,ledger.signed(CYCLE))),'Invalid experiment')
    roll.resource_check()
    rows=assign(cfg)
    with roll.bank(*past.s.old.components()) as (models,_):
        actor=models.identity
        check(actor==load(past.s.old.AUTH)['actor'],'Wrong optical parent')
    judge=reviewer.verify_reviewer()
    bundle=digest(serial([actor,digest(HERE/'continuation_teacher.py'),digest(HERE/'continuation.py'),digest(PLAN)]))
    ledger.allocate(CYCLE,PLAN,rows,bundle,previous())
    publish(SCHEDULE,dict(rows=rows))
    files=[PLAN,SCHEDULE,DESIGN,ledger.signed(CYCLE),ledger.locked(past.CYCLE),
           past.REPORT/'verification.json',past.SCHEDULE,past.s.old.AUTH,past.s.old.components()[0]/'bundle.json',
           roll.CONTEXT,reviewer.FREEZE,roll.calibrate.RESULT,roll.WEIGHTS,opening.FIT,
           HERE/'continuation.py',HERE/'continuation_teacher.py',HERE/'tests/test_continuation.py',
           HERE/'parent_space.py',HERE/'coord_practice.py',HERE/'clearance_teacher.py',HERE/'demo_support.py',
           HERE/'release_ledger.py',HERE/'registry.py',HERE/'release_rollin.py',HERE/'joint.py',
           HERE/'entry_replay.py',HERE/'clearance_replay.py',HERE/'reviewer.py',HERE/'response.py',
           ROOT/'sim/revisewam_v2/scene.py',ROOT/'sim/revisewam_v2/preparation.py',
           ROOT/'sim/revisewam_v22/readback.py',ROOT/'training/revision_v21/executor.py',
           ROOT/'training/revision_v21/instrument.py',*roll.motor.runtime_files(),*roll.instruments.sources()]
    publish(AUTH,dict(sources=hashes(files),time_ns=time.time_ns(),actor=actor,bundle=bundle,
            reviewer=judge,role=cfg['role'],assisted=True,training=False,external=False,
            promotion=False,confirmation=False,live_selection=False))


def jobs():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    rows=load(SCHEDULE)['rows']
    cert=load(ledger.signed(CYCLE))
    check(rows==assign(load(PLAN)) and auth['role']=='actor_rollin_fit' and auth['assisted']
          and cert['rows']==digest(serial(rows)) and cert['plan']==digest(PLAN)
          and cert['bundle']==auth['bundle'],'Assignment mismatch')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['bundle'],STORE,previous())


class TrainingBroker(joint.Actors):
    """The selected actor owns the prefix. No synthetic receipt is attributed to the actor."""
    def __init__(self,models,row,save=None):
        check(row['role']=='actor_rollin_fit' and row['condition'] in CONDITIONS,'Teaching forbidden')
        super().__init__(models.transit,models.place)
        self.delay=CONDITIONS[row['condition']]
        self.place.features=None
        self.transit.extra=None
        self.teacher=None
        self.trigger=b''
        self.labels=[]
        self.severe=self.calls=0
        self.save=save
        self.first=None

    def predict(self,p,pixel,arm):
        if self.teacher is None:
            raw,key=super().predict(p,pixel,arm)
            self.calls+=1
            if p.stage!=2:return raw,key
            target,event,_,self.severe,override=executor.guarded(p.q[-1],raw,2,arm,self.severe)
            check(not override,'Latched jaw')
            if event!=0 or self.severe>=5 or target[7:].sum(dtype=np.float64)<.045:return raw,key
            self.trigger=bytes.fromhex(key)+raw.tobytes()
            self.first=p.tick
            if self.save is not None:publish(self.save/'trigger.bin',self.trigger)
            self.teacher=Continuation()
        check(p.stage==2 and self.first+len(self.labels)==p.tick and arm=='P1','Wrong intervention tick')
        label=self.teacher.step(p.q[-1],p.previous)
        entry=np.zeros(1,SUPERVISION)
        entry['tick']=p.tick
        entry['event']=label.event
        entry['phase']=label.phase
        entry['motion']=label.action is not None
        raw=np.zeros(executor.FLOATS,np.float32)
        raw[64+label.event]=1.
        if label.action is not None:
            entry['desired']=label.action
            raw[:7]=label.action[:7]-p.q[-1,:7]
            raw[7]=.002 if len(self.labels)<self.delay else label.action[7]
        self.labels.append(entry.tobytes())
        return raw,digest(b'fit-only-teaching-step'+pack(p,pixel)+entry.tobytes()+raw.tobytes())

    def describe(self):
        return dict(learned_calls=self.calls,transition=self.first,assistance=len(self.labels),
             refused=self.teacher is not None and self.teacher.terminal and
             np.frombuffer(self.labels[-1],SUPERVISION)['event'].item()==2)


def execute(env,row,f,models,sensor):
    actors=TrainingBroker(models,row,f)
    wrapper=Logged(env)
    tr=joint.JointTrace(wrapper,f,env.prepare(row),'actor')
    tr.actual=(f/'readback.bin').open('xb',buffering=0)
    tr.variant='both'
    tr.instrument=sensor
    tr.carry=actors.transit
    tr.carry.extra=None
    actors.started=False
    actors.place.features=None
    tr.delta=np.asarray(load(opening.FIT)['delta_mm']['arrival'])
    tr.info.update(role=row['role'],carry_variant='both',bundle=actors.identity)
    def admit(w,q):
        check(w is tr.views[1] and np.array_equal(q,tr.q[-1]) and tr.frames[-1]==len(tr.targets)
              and tr.stage==1 and not actors.started,'Noncausal placement')
        value=sensor('arrival',w,tr.views[0],np.stack(tr.q[-5:]))
        publish(f/'admission.json',dict(value,tick=len(tr.targets),issued_ns=time.time_ns()))
        if value['decision']['admit'] is True:
            actors.place.features=value['measurement']['parameters'][:6]
        return value['decision']['admit']
    with patch.object(executor,'arrival',admit):
        try:status=executor.execute(tr,PickupV2(*row['goal']),actors,'P1')
        except End as exc:status=str(exc)
    if actors.first is None:publish(f/'trigger.bin',b'')
    publish(f/'supervision.bin',b''.join(actors.labels))
    tr.info.update(**actors.describe(),source='learner_then_teacher',engineered_control=True,condition=row['condition'])
    tr.finish(status)
    check(len(wrapper.rows)==len(tr.targets) and (not actors.started or tr.info['arrived'] is True),
          'Readback or eligibility')
    return status


def worker(layout):
    check(layout in ('IO','OI'),'Unknown rack')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),roll.bank(*past.s.old.components()) as (actors,sensor):
        check(actors.identity==load(AUTH)['actor'],'Changed policy')
        roll.resource_check()
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
                    kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,row in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Pause before lease')
            folder=STORE/row['slot']
            claim(folder,row,digest(AUTH))
            status=execute(env,row,folder,actors,sensor)
            book.capture(folder.name,status)
            print('SIGNED',layout,i+1,len(todo),flush=True)


def verify_trial(folder,row,authority,models,optical):
    actors=TrainingBroker(models,row)
    check(consumed(folder,row,authority),'No authorized motor start')
    cmd=load(folder/'command.json')
    info=load(folder/'outcome.json')
    m=unpack(folder/'motion.npz')
    crops=unpack(folder/'images.npz')['crops']
    u=prefix.written(folder,m)
    ws,wr=camera(folder/'start-workspace.png'),camera(folder/'start-wrist.png')
    xyz,axis=pickup_frame(ws,wr,m['q'][0])
    check(info['actor']==actors.identity==info['bundle'] and cmd['goal']==row['goal']
          and cmd['source']=='actor' and info['source']=='learner_then_teacher' and info['role']==row['role']
          and info['carry_variant']==row['arm']=='both' and info['arm']=='P1'
          and info['condition']==row['condition'] and info['engineered_control']
          and np.array_equal(cmd['local']['tab_xyz'],xyz) and np.array_equal(cmd['local']['tab_axis'],axis)
          and np.array_equal(images(ws,wr),crops[0]),'Wrong actor or visual goal')
    actors.transit.extra=entry_replay.motor_goal(folder,m,row,info,optical)
    actors.started=False
    actors.place.features=None
    t=info['boundaries'].get('arrival')
    if t is not None:
        value=optical('arrival',camera(folder/'arrival-wrist.png'),camera(folder/'arrival-workspace.png'),
                      m['q'][t-4:t+1])
        saved=load(folder/'admission.json')
        check(saved['tick']==t and all(value[k]==saved[k] for k in ('decision','measurement'))
              and value['decision']['admit'] is info['arrived'],'Changed admission')
        if info['arrived'] is True:
            actors.place.features=value['measurement']['parameters'][:6]
    log=np.fromfile(folder/'motor.bin',executor.LOG)
    current=None
    for (p,pix,applied),r in zip(instrument.packets(folder,m,info,cmd,crops),log,strict=True):
        if p.stage!=current:
            check((current,p.stage) in ((None,0),(0,1),(1,2)),'Unassigned invocation')
            if p.stage==2:check(p.tick==t and info['arrived'] is True,'Invalid PLACE')
            current=p.stage
            count=0
        raw,key=actors.predict(p,pix,'P1')
        check(key==r['sha'].tobytes().hex() and np.array_equal(raw,r['raw'])
              and p.stage==r['stage'],'Changed policy output')
        target,code,why,count,override=executor.guarded(p.q[-1],raw,p.stage,'P1',count)
        check(not override and not r['override'] and why==r['reason'] and np.array_equal(target,r['target'])
              and applied==(code!=2 and count<5) and (not applied or np.array_equal(target,u[p.tick])),
              'Veto, event or write mismatch')
    hold=int((m['stage']==3).sum())
    check((info['status']=='withdrawn' and hold==45 and np.all(u[-45:]==u[-46]))
          or (info['status']!='withdrawn' and hold==0),'Invalid hold')
    check(actors.trigger==(folder/'trigger.bin').read_bytes() and
          b''.join(actors.labels)==(folder/'supervision.bin').read_bytes() and
          all(info[k]==v for k,v in actors.describe().items()),'Changed handover or correction')
    check(len(log)==actors.calls+len(actors.labels)-int(actors.first is not None),'Call accounting')
    return dict(slot=folder.name,seal=digest(folder/'seal.json'),calls=len(log),written=len(u),
                status=info['status'],grasp=int((m['stage']==0).sum()),carry=int((m['stage']==1).sum()),
                place=int((m['stage']==2).sum()),hold=hold,invoked=actors.started)


def review(f,ready,judge):
    if not ready:return dict(packet=None,answer='u')
    rgb=np.stack([camera(f/(t+'-'+v+'.png')) for t in ('start','settled')
                  for v in ('comparison','workspace')])
    vote=judge(rgb)
    check(vote.instrument==load(AUTH)['reviewer'] and vote.pixels==digest(rgb.tobytes()),'Wrong reviewer')
    return dict(packet=vote.pixels,answer=vote.answer)


def lock():
    rows=jobs()
    if not ledger.locked(CYCLE).exists():recorder(rows).finish()
    book=ledger.authorize(CYCLE,previous())
    random.Random(23129).shuffle(rows)
    calls={}
    with reviewer.clean() as judge:
        for row in rows:
            f=STORE/row['slot']
            check(book.sources[f.name].payload==digest(f/'seal.json'),'Changed trial')
            verify(f,load(f/'seal.json'))
            calls[f.name]=review(f,load(f/'outcome.json')['status']=='withdrawn',judge)
    publish(BLIND,dict(authority=digest(AUTH),head=book.head,calls=calls,
                       created=time.time_ns(),external=False))


def first(mask):
    ids=np.flatnonzero(mask)
    return int(ids[0]) if len(ids) else None


def characterize(row,item,call):
    f=STORE/row['slot']
    info=load(f/'outcome.json')
    m=unpack(f/'motion.npz')
    labels=np.fromfile(f/'supervision.bin',SUPERVISION)
    start=info['transition']
    result=dict(item,condition=row['condition'],group=row['group'],pair=row['pair'],layout=row['layout'],
            goal=row['goal'],transition=start,learned=info['learned_calls'],teaching=len(labels),
            request=None,opened=None,rise=None,clear=False,seat=False,eligible_entry=False,**call)
    if start is None:
        check(not len(labels) and not (f/'trigger.bin').stat().st_size,'Unexpected transition')
        return result
    check(start>=item['grasp']+item['carry'] and len(labels) and
          np.array_equal(labels['tick'],start+np.arange(len(labels))),'Missing correction')
    t=start
    end=item['written']-item['hold']
    applied=m['targets'][t:end]
    n=len(applied)
    check(len(labels) in (n,n+1) and labels['motion'][:n].all() and
          (labels['desired'][:n,7:]==np.float32(.04)).all(),'Masked or coached delay')
    count=min(n,CONDITIONS[row['condition']])
    check(np.all(applied[:count,7:]==np.float32(.002)) and
          np.all(applied[count:,7:]==np.float32(.04)),'Changed exercise')
    q=m['q'][t:end+1]
    gap=q[:,7:].sum(1,dtype=np.float64)
    good=bool(.016<=gap[0]<.035)
    request=first(applied[:,7:].sum(1,dtype=np.float64)>=.045)
    opened=first((np.arange(len(q))>request)&(gap>=.045)) if request is not None else None
    z=np.asarray([tip_pose(x)[0][2] for x in q])
    rise=float((max(z[:opened])-z[0])*1000)
    clear=bool(good and opened is not None and rise<2. and info['status']=='withdrawn' and
               labels[-1]['phase']==b'finish' and item['hold']==45 and
               np.all(m['q'][t+opened:,7:].sum(1,dtype=np.float64)>=.045) and
               tip_pose(m['q'][-1])[0][2]>=.09)
    result.update(request=request,opened=opened,rise=rise,eligible_entry=good,clear=clear,
                  seat=bool(clear and call['answer']=='s'),last=labels[-1]['phase'].decode())
    return result


def summary(records):
    check(len(records)==len({r['slot'] for r in records})==112 and len({r['group'] for r in records})==4,
          'Wrong population')
    pairs={}
    for r in records:
        arms=pairs.setdefault(r['pair'],{})
        check(r['condition'] in CONDITIONS and r['condition'] not in arms and
              (not r['seat'] or (r['clear'] and r['answer']=='s')),'Pair mismatch')
        arms[r['condition']]=r
    check(len(pairs)==56,'Missing pair')
    common=[]
    for arms in pairs.values():
        a,b=[arms[k] for k in CONDITIONS]
        check(all(a[k]==b[k] for k in ('group','goal','layout')),'Different assignment')
        if a['clear'] and b['clear']:common.append((a,b))
    def coverage(arms):
        rows=[v[0] for v in arms]
        return dict(n=len(rows),groups=len({v['group'] for v in rows}),
                    racks=len({v['layout'] for v in rows}),intents=len({tuple(v['goal']) for v in rows}),
                    heights=len({v['goal'][1] for v in rows}))
    cleared=coverage(common)
    seated=coverage([(a,b) for a,b in common if a['seat'] and b['seat']])
    def count(rows):
        return dict(n=len(rows),entered=sum(v['place']>0 for v in rows),
            started=sum(v['transition'] is not None for v in rows),
            opened=sum(v['eligible_entry'] and v['opened'] is not None for v in rows),
            clear=sum(v['clear'] for v in rows),seat=sum(v['seat'] for v in rows),
            unknown=sum(v['clear'] and v['answer']=='u' for v in rows),
            statuses=dict(Counter(v['status'] for v in rows)))
    stats={k:count([r for r in records if r['condition']==k]) for k in CONDITIONS}
    passes=bool(all(c['opened']>=24 and c['clear']>=.75*c['started'] for c in stats.values())
                and cleared['n']>=16 and cleared['groups']==4 and cleared['racks']==cleared['heights']==2
                and cleared['intents']>=4 and seated['n']>=12 and seated['racks']==2 and seated['groups']>=3)
    return dict(assigned=len(records),arms=stats,paired_clear=cleared,paired_seat=seated,
           permits_learning_study=passes,**{k:sum(r[k] for r in records) for k in
                    ('written','hold','learned','teaching','calls','place')})


def audit():
    cv2.setNumThreads(1)
    rows=jobs()
    book=ledger.authorize(CYCLE,previous())
    blind=load(BLIND)
    check(blind['head']==book.head and blind['authority']==digest(AUTH)
          and set(blind['calls'])==set(book.slots),'Unbound reviewer lock')
    random.Random(23130).shuffle(rows)
    records=[]
    with roll.bank(*past.s.old.components()) as (models,optical),reviewer.clean() as judge:
        check(models.identity==load(AUTH)['actor'],'Wrong actor')
        for idx,row in enumerate(rows):
            f=STORE/row['slot']
            check(book.sources[f.name].payload==digest(f/'seal.json'),'Missing source')
            item=verify_trial(f,row,digest(AUTH),models,optical)
            call=review(f,item['status']=='withdrawn',judge)
            check(call==blind['calls'][f.name],'Changed reviewer prediction')
            records.append(characterize(row,item,call))
            print('VERIFIED',idx+1,flush=True)
    publish(RESULT,dict(summary=summary(records),records=records,authority=digest(AUTH),
                blind=digest(BLIND),head=book.head,training=False,external=False,promotion=False,
                role='actor_rollin_fit',assisted=True,task_credit=False,confirmation=False))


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
