"""Fresh command delay assay. Every recorded start is diagnostic, with zero task credit."""
from collections import Counter
from contextlib import contextmanager,ExitStack
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import random
import shutil
import sys
import time
import traceback
import cv2
import numpy as np
from training.revision_v2.collect import lease
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import tip_pose,pickup_frame,images
from training.revision_v21 import executor,opening,instrument
from training.revision_v21.journal import claim,consumed
from training.revision_v21.recovery import host_available
from . import completion_live as t,completion_response_client as service
from . import completion_bank_check as bank_check
from . import release_ledger as ledger,release_rollin as roll,joint
from . import entry_replay,clearance_replay as prefix
from .registry import Allocation,Registry,authenticate,envelope
from .response import Logged,End
from .contracts import ROOT,HERE,DESIGN,OUT,PickupV2,check,serial,load,digest,verify,hashes,publish

CYCLE='completion-response'
STORE=OUT/CYCLE
REPORT=ROOT/'reports/revision-v22-completion-response-20261215'
PLAN=ROOT/'plans/revision-v22-completion-response.json'
PROTOCOL=REPORT/'protocol.json'
AUTH=REPORT/'authority.json'
SCHEDULE=REPORT/'assignments.json'
RESULT=REPORT/'result.json'
DELAY=36
POLICIES=('finish','feedback')
MODES=('normal','delay')


def history():
    prior=t.previous()
    return (*prior,ledger.authorize(t.CYCLE,prior,use='screen'))


def assign(cfg):
    check(cfg['delay']==DELAY and cfg['trials']==48 and cfg['parents']==3 and
          tuple(cfg['policies'])==POLICIES and tuple(cfg['conditions'])==MODES,'Invalid scope')
    rng=random.Random(cfg['seed']+1)
    rows=[]
    past=(t.fit.practice.past.SCHEDULE,t.fit.practice.SCHEDULE,t.SCHEDULE)
    for jitter,g in t.space.draw(cfg['seed'],3,past):
        for rack in ('IO','OI'):
            actions=[(a,b,z) for a in POLICIES for b in MODES for z in (13,17)]
            rng.shuffle(actions)
            for a,b,z in actions:
                pair=digest(serial([CYCLE,g,rack,z]))
                rows.append(dict(group=g,slot=digest(serial([pair,a,b])),pair=pair,role=cfg['role'],
                      goal=[12,z],layout=rack,jitter=jitter,mode='flat2',gap=16,arm='both',policy=a,condition=b))
    check(len({r['slot'] for r in rows})==48 and set(Counter(r['pair'] for r in rows).values())=={4},
          'Missing sibling')
    return rows


def protocol():
    cfg=load(PLAN)
    check(cfg['role']=='intervention_test' and not any(cfg[k] for k in
          ('external','training','selection','promotion','confirmation','review')) and
          cfg['design']==digest(DESIGN) and not t.BLIND.exists() and not t.RESULT.exists(),
          'Unregistered or late')
    files=[DESIGN,PLAN,t.PLAN,t.AUTH,t.SCHEDULE,t.fit.AUTH,t.fit.RESULT,t.port.RESULT,bank_check.AUTH,
           HERE/'completion_response.py',HERE/'completion_response_client.py',HERE/'completion_live.py',
           HERE/'tests/test_completion_response.py',HERE/'release_ledger.py',HERE/'registry.py',
           HERE/'joint.py',HERE/'entry_replay.py',HERE/'parent_space.py',
           ROOT/'training/revision_v21/executor.py',*service.runtime_files()]
    publish(PROTOCOL,dict(sources=hashes(files),rows=digest(serial(assign(cfg))),created=time.time_ns(),
                       live=False,training=False,confirmation=False))


def cleared():
    p=load(PROTOCOL)
    verify(ROOT,p['sources'])
    data=load(t.RESULT)
    bank=load(bank_check.RESULT)
    check(p['created']<load(t.BLIND)['created'] and data['head']==history()[-1].head and
          data['authority']==digest(t.AUTH) and data['blind']==digest(t.BLIND)
          and t.summary(data['records'])==data['summary'] and
          bank['authority']==digest(bank_check.AUTH) and bank['validation']==digest(t.RESULT)
          and all(data['summary']['totals'][k]['opened']>=24 and
                  bank['results'][k]['numerical_pass'] and len(bank['results'][k]['records'])==42
                  for k in POLICIES),'No response test authority')
    t.jobs()


@contextmanager
def banks():
    with ExitStack() as stack:
        upstream=stack.enter_context(roll.client())
        check(upstream.identity==load(roll.entry.AUTH)['actors']['arrival'],'Upstream drift')
        sensor=stack.enter_context(roll.instruments.isolated(motor=load(roll.WEIGHTS),
                                   calibration=load(roll.calibrate.RESULT)['radius']))
        models={}
        for name in POLICIES:
            root=Path(stack.enter_context(TemporaryDirectory(prefix='response22-')))
            directory,manifest,ctx=t.fit.source()
            fit=load(t.fit.RESULT)
            if name=='feedback':directory,manifest=t.fit.MOTOR,fit['feedback']
            place=service.ResponseClient(root,directory,manifest,ctx,t.fit.HEAD,fit['head'])
            stack.callback(place.close)
            models[name]=joint.Actors(upstream,place)
        yield models,sensor


def allocate_intervention(cycle,plan,rows,bundle,prior):
    # Intervention evidence is screen-only on the routing lane, never actor fit.
    check(cycle==CYCLE and all(r['role']=='intervention_test' for r in rows),'Wrong intervention')
    signer=ledger.private()
    public=signer.public_key().public_bytes_raw()
    items=tuple(Allocation(r['slot'],r['group'],r['role'],'route',cycle,bundle,digest(serial(r['jitter'])))
                for r in rows)
    stamp=time.time_ns()
    parent=prior[-1].head
    scope=digest(serial([digest(plan),digest(serial(rows))]))
    sig=signer.sign(envelope('allocation',scope,parent,stamp,items))
    book=Registry(public,scope,parent,stamp,items,sig,prior=prior)
    publish(ledger.signed(cycle),dict(cycle=cycle,scope=scope,plan=digest(plan),rows=digest(serial(rows)),
            bundle=bundle,public=public.hex(),created=stamp,signature=sig.hex(),parent=parent,root=book.root,
            allocations=[asdict(a) for a in items]))


def signed_screen():
    book=ledger.open_book(CYCLE,history())
    record=load(ledger.locked(CYCLE))
    signature=bytes.fromhex(record.pop('signature'))
    authenticate(book.key,signature,serial(record))
    check(record['allocation']==digest(ledger.signed(CYCLE)),'Allocation mismatch')
    for item in record['records']:ledger.ingest(book,item)
    check(sorted(book.review)==list(map(tuple,record['pairs'])),'Flag set changed')
    if book.review:
        resolution=record['distinct']
        book.clear_distinct(resolution['stamp'],bytes.fromhex(resolution['signature']))
    book.freeze(record['head'])
    book.authorize('intervention_test','screen','route',tuple(book.slots),cycle=CYCLE,expected=record['head'])
    return book


def register():
    cleared()
    roll.resource_check()
    check(not any(p.exists() for p in (AUTH,STORE,SCHEDULE,ledger.signed(CYCLE))),'Already enrolled')
    rows=assign(load(PLAN))
    check(digest(serial(rows))==load(PROTOCOL)['rows'],'Assignment changed')
    with banks() as (models,_):
        versions={k:v.identity for k,v in models.items()}
        roll.resource_check()
    bundle=digest(serial([versions,digest(PROTOCOL)]))
    allocate_intervention(CYCLE,PLAN,rows,bundle,history())
    publish(SCHEDULE,dict(rows=rows))
    files=[PROTOCOL,SCHEDULE,t.RESULT,t.BLIND,ledger.locked(t.CYCLE),bank_check.RESULT,ledger.signed(CYCLE)]
    publish(AUTH,dict(sources=hashes(files),models=versions,bundle=bundle,time_ns=time.time_ns(),
            role='intervention_test',training=False,external=False,confirmation=False,promotion=False))


def jobs():
    cleared()
    authority=load(AUTH)
    verify(ROOT,authority['sources'])
    rows=load(SCHEDULE)['rows']
    check(rows==assign(load(PLAN)) and digest(serial(rows))==load(PROTOCOL)['rows']
          and authority['bundle']==digest(serial([authority['models'],digest(PROTOCOL)]))
          and authority['role']=='intervention_test','Wrong execution contract')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['bundle'],STORE,history())


class Challenge(joint.Actors):
    def __init__(self,bank,row,record=None):
        check(row['role']=='intervention_test' and row['condition'] in MODES,'Wrong data role')
        super().__init__(bank.transit,bank.place)
        self.place.features=None
        self.transit.extra=None
        self.delay=DELAY if row['condition']=='delay' else 0
        self.trigger=None
        self.count=0
        self.severe=0
        self.record=record
        self.original=[]

    def proposals(self):
        return np.asarray(self.original,dtype='<f4').reshape(-1,executor.FLOATS)

    def predict(self,p,pix,arm):
        raw,key=super().predict(p,pix,arm)
        if p.stage!=2:return raw,key
        self.original.append(raw.copy())
        if self.record is not None:self.record.write(raw.tobytes())
        q=p.q[-1]
        u,code,why,self.severe,override=executor.guarded(q,raw,2,arm,self.severe)
        check(not override,'Unexpected override')
        continuing=code==0 and self.severe<5
        if (self.trigger is None and continuing and q[7:].sum(dtype=np.float64)<.045
            and u[7:].sum(dtype=np.float64)>=.045):
            self.trigger=p.tick
        active=bool(continuing and self.trigger is not None and p.tick-self.trigger<self.delay)
        if active:
            raw=raw.copy()
            raw[7]=np.float32(.002)
            self.count+=1
        # Acknowledgement is separate from the actor packet. The next history
        # must still carry the exact applied target at every joint.
        self.place.channel.send_bytes(b'1' if active else b'0')
        return raw,key


def execute(env,row,f,bank,sensor):
    check(row['condition'] in MODES and row['role']=='intervention_test','Unassigned intervention')
    record=(f/'learner.bin').open('xb',buffering=0)
    actors=Challenge(bank,row,record)
    wrapper=Logged(env)
    tr=joint.JointTrace(wrapper,f,env.prepare(row),'actor')
    tr.actual=(f/'readback.bin').open('xb',buffering=0)
    tr.variant='both'
    tr.instrument=sensor
    tr.carry=actors.transit
    tr.delta=np.asarray(load(opening.FIT)['delta_mm']['arrival'])
    tr.info.update(role=row['role'],carry_variant='both',bundle=actors.identity)
    def admit(w,q):
        check(w is tr.views[1] and np.array_equal(q,tr.q[-1]) and tr.frames[-1]==len(tr.targets)
              and tr.stage==1 and not actors.started,'Noncausal placement')
        value=sensor('arrival',w,tr.views[0],np.stack(tr.q[-5:]))
        publish(f/'admission.json',dict(value,tick=len(tr.targets),issued_ns=time.time_ns()))
        if value['decision']['admit'] is True:
            actors.measurement=value['measurement']['parameters']
            actors.place.features=actors.measurement[:6]
        return value['decision']['admit']
    with patch.object(executor,'arrival',admit):
        try:status=executor.execute(tr,PickupV2(*row['goal']),actors,'P1')
        except End as exc:status=str(exc)
    tr.info.update(source='delay_assay',assistance=actors.count,trigger=actors.trigger,engineered_control=True,condition=row['condition'])
    record.close()
    check((f/'learner.bin').read_bytes()==actors.proposals().tobytes(),'Unlogged intervention')
    tr.finish(status)
    check(len(wrapper.rows)==len(tr.targets) and (not actors.started or tr.info['arrived'] is True),
          'Readback or eligibility')
    return status


def verify_trial(folder,row,authority,bank,optical):
    actors=Challenge(bank,row)
    check(consumed(folder,row,authority),'No authorized motor start')
    cmd=load(folder/'command.json')
    info=load(folder/'outcome.json')
    m=unpack(folder/'motion.npz')
    crops=unpack(folder/'images.npz')['crops']
    u=prefix.written(folder,m)
    ws,wr=camera(folder/'start-workspace.png'),camera(folder/'start-wrist.png')
    xyz,axis=pickup_frame(ws,wr,m['q'][0])
    check(info['actor']==actors.identity==info['bundle'] and cmd['goal']==row['goal']
          and cmd['source']=='actor' and info['source']=='delay_assay' and info['condition']==row['condition'] and info['role']==row['role']
          and info['carry_variant']==row['arm']=='both' and info['arm']=='P1'
          and row['condition'] in MODES and info['engineered_control']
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
            actors.measurement=value['measurement']['parameters']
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
    proposal=actors.proposals()
    check(actors.count==info['assistance'] and actors.trigger==info['trigger'] and proposal.tobytes()==(folder/'learner.bin').read_bytes(),
          'Learner proposal mismatch')
    place=int((m['stage']==2).sum())
    check(len(proposal) in (place,place+1),'Missing proposals')
    return dict(slot=folder.name,seal=digest(folder/'seal.json'),calls=len(log),written=len(u),
             status=info['status'],place=place,assisted=actors.count,hold=hold,trigger=actors.trigger,proposed=len(proposal))


def characterize(f,row,item):
    m=unpack(f/'motion.npz')
    log=np.fromfile(f/'motor.bin',executor.LOG)
    proposed=np.fromfile(f/'learner.bin','<f4').reshape(-1,executor.FLOATS)
    routed=log[log['stage']==2]['raw']
    check(len(proposed)==len(routed)==item['proposed'] and
          np.array_equal(routed[:,:7],proposed[:,:7]) and np.array_equal(routed[:,8:],proposed[:,8:]),
          'Changed policy arm or exit')
    target=item['trigger']
    delay=DELAY if row['condition']=='delay' else 0
    offset=np.flatnonzero(log['stage']==2)
    edited=np.zeros(len(proposed),bool)
    if target is not None:
        i=np.flatnonzero(offset==target)
        check(len(i)==1 and proposed[i[0],7]*2>=.045,'Missing release proposal')
        edited[i[0]:i[0]+item['assisted']]=True
    check(item['assisted']==int(edited.sum())<=delay and
          np.array_equal(routed[~edited,7],proposed[~edited,7]) and
          (routed[edited,7]==np.float32(.002)).all(),'Unscheduled substitution')
    data=t.reduce(row,dict(item),load(f/'outcome.json'),m,log,dict(answer='u',packet=None),0)
    # No task scoring. The sensor events give the post-trigger release and terminal timing.
    start=data['events']['D']['tick'] if data['request'] else None
    response=data['events']['O']['tick'] if data['opened'] else None
    values=dict(item,group=row['group'],pair=row['pair'],policy=row['policy'],condition=row['condition'],
           layout=row['layout'],goal=row['goal'],accepted=start,opened=response,
           finish=data['issued_finish'],finish_mm=data['before_mm'],settled_mm=data['settled_mm'],
           valid_finish=data['valid_finish'],closed_finish=data['closed_finish'],rise_mm=None,
           trigger_gap_mm=None,min_gap_mm=None,dips=len(data['events']['dips']),clear=data['clear'],
           response=False)
    if target is None:
        return dict(values,reason='no_opportunity')
    end=item['written']-item['hold']
    check(target<end and (response is None or target<response<=end) and
          (start is None or start>=target),'Sequence mismatch')
    q=m['q'][target:response if response is not None else end+1]
    gap=q[:,7:].sum(1,dtype=np.float64)
    heights=np.asarray([tip_pose(x)[0][2] for x in q])
    rise=float(heights.max()-heights[0])
    values.update(rise_mm=1000*rise,trigger_gap_mm=float(gap[0]*1000),min_gap_mm=float(gap.min()*1000))
    tests=[('ineligible_gap',.016<=gap[0]<.035),('delay_incomplete',item['assisted']==delay),
           ('gap_loss',gap.min()>=.016),('early_ascent',rise<.002),
           ('no_request',start is not None and start>=target+delay),
           ('no_response',response is not None),('reclosed',not values['dips']),
           ('invalid_finish',data['valid_finish']),('uncleared',data['clear'] and item['hold']==45)]
    failures=[k for k,ok in tests if not ok]
    return dict(values,response=not failures,reason=failures[0] if failures else 'complete')


def summary(records):
    check(len(records)==len({r['slot'] for r in records})==48 and len({r['group'] for r in records})==3,
          'Wrong denominator')
    pairs={}
    for r in records:
        key=(r['policy'],r['condition'])
        pair=pairs.setdefault(r['pair'],{})
        check(key not in pair and key[0] in POLICIES and key[1] in MODES and
              r['response']==(r['reason']=='complete'),'Arm collision')
        if r['response']:
            check(r['trigger'] is not None and r['opened'] is not None and
                  r['trigger']+r['assisted']<=r['accepted']<r['opened']<=r['finish']
                  and r['assisted']==(DELAY if key[1]=='delay' else 0) and
                  r['valid_finish'] and r['clear'] and not r['dips'] and r['min_gap_mm']>=16.
                  and r['rise_mm']<2. and 16.<=r['trigger_gap_mm']<35.,'Ineligible credit')
        pair[key]=r
    check(len(pairs)==12 and all(len(d)==4 and
          len({(x['group'],x['layout'],tuple(x['goal'])) for x in d.values()})==1 for d in pairs.values()),
          'Different contrast')
    def stats(arm,condition):
        rows=[v[arm,condition] for v in pairs.values()]
        return dict(n=len(rows),responded=sum(r['response'] for r in rows),
                    triggered=sum(r['trigger'] is not None for r in rows),
                    opened=sum(r['opened'] is not None for r in rows),
                    early_ascent=sum(r['rise_mm'] is not None and r['rise_mm']>=2. for r in rows),
                    **{k:sum(r[k] for r in rows) for k in ('closed_finish','valid_finish','clear')},
                    failures=dict(Counter(r['reason'] for r in rows)))
    def wins(a,b,m):
        return sorted(k for k,d in pairs.items() if d[a,m]['response'] and not d[b,m]['response'])
    counts={a:{c:stats(a,c) for c in MODES} for a in POLICIES}
    changes={m:dict(gains=wins('feedback','finish',m),lost=wins('finish','feedback',m)) for m in MODES}
    successes=[r for r in records if r['condition']=='delay' and r['policy']=='feedback' and r['response']]
    valid=bool(len(successes)>=8 and len({v['layout'] for v in successes})==2
               and len({tuple(v['goal']) for v in successes})==2 and len({v['group'] for v in successes})==3
               and len(successes)>=counts['finish']['delay']['responded']+3 and
               counts['feedback']['normal']['responded']>=counts['finish']['normal']['responded'])
    return dict(stats=counts,changes=changes,evidence=valid,assigned=len(records),
               **{k:sum(r[k] for r in records) for k in ('calls','assisted','written','proposed')})


def worker(layout):
    check(layout in ('IO','OI'),'Invalid rack')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),banks() as (models,sensor):
        check({k:m.identity for k,m in models.items()}==load(AUTH)['models'],'Wrong actor')
        roll.resource_check()
        from isaaclab.app import AppLauncher
        launcher=AppLauncher(headless=True,enable_cameras=True,
            kit_args='--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false')
        from sim.revisewam_v2.preparation import make
        env=make(layout)
        for i,row in enumerate(todo):
            check(host_available()>=5000 and shutil.disk_usage(OUT).free>15_000_000_000,'Pause before lease')
            f=STORE/row['slot']
            claim(f,row,digest(AUTH))
            status=execute(env,row,f,models[row['policy']],sensor)
            book.capture(f.name,status)
            print('SIGNED',layout,i+1,len(todo),flush=True)


def audit():
    rows=jobs()
    if not ledger.locked(CYCLE).exists():recorder(rows).finish()
    book=signed_screen()
    random.Random(23320).shuffle(rows)
    results=[]
    with banks() as (models,optical):
        check({k:m.identity for k,m in models.items()}==load(AUTH)['models'],'Changed actors')
        for row in rows:
            f=STORE/row['slot']
            check(digest(f/'seal.json')==book.sources[f.name].payload,'Changed recording')
            verify(f,load(f/'seal.json'))
            item=verify_trial(f,row,digest(AUTH),models[row['policy']],optical)
            results.append(characterize(f,row,item))
            print('VERIFIED',len(results),flush=True)
    publish(RESULT,dict(head=book.head,authority=digest(AUTH),records=results,summary=summary(results),
                       external=False,training=False,task_credit=False,promotion=False,confirmation=False))


def main():
    op=sys.argv[1]
    if op=='protocol':protocol()
    elif op=='register':register()
    elif op=='audit':audit()
    else:
        try:worker(op)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)


if __name__=='__main__':main()
