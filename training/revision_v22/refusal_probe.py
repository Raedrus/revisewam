"""M2 screen-only. No training, task labels, privilege, or deployment overrides."""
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
from . import release_ledger as ledger,release_rollin as roll,joint,release_replay
from . import entry_replay,clearance_replay as prefix,settling_practice as s
from . import withdrawal_probe as probe,withdrawal_sequential as sequential
from .registry import Allocation,Registry,authenticate,envelope
from .response import Logged,End
from .contracts import ROOT,HERE,DESIGN,OUT,PickupV2,check,serial,load,digest,verify,hashes,publish

CYCLE='refusal-probe'
PLAN=ROOT/'plans/revision-v22-release-refusal.json'
STORE=OUT/'stability'/CYCLE
AUTH=s.REPORT/'refusal-authority.json'
SCHEDULE=s.REPORT/'refusal-assignments.json'
RESULT=s.REPORT/'refusal-result.json'


def history():
    prior=s.prior()
    return (*prior,ledger.authorize(s.CYCLE,prior))


def assign(cfg):
    check(cfg['parents']==3 and cfg['trials']==24 and cfg['role']=='intervention_test','Screen only')
    earlier=(roll.SCHEDULE,s.old.valid.SCHEDULE,s.old.q.SCHEDULE,s.old.paired.SCHEDULE,s.old.SCHEDULE,s.SCHEDULE)
    rows=[]
    rng=random.Random(cfg['seed']+1)
    for jitter,g in roll.new_groups(cfg['seed'],3,earlier):
        for rack in ('IO','OI'):
            actions=[(z,a) for z in (13,17) for a in ('ordinary','refusal')]
            rng.shuffle(actions)
            for z,arm in actions:
                pair=digest(serial([CYCLE,g,rack,z]))
                rows.append(dict(group=g,slot=digest(serial([pair,arm])),pair=pair,role=cfg['role'],
                    goal=[12,z],layout=rack,jitter=jitter,mode='flat2',gap=16,arm='both',condition=arm))
    check(len({r['slot'] for r in rows})==24 and set(Counter(r['pair'] for r in rows).values())=={2},
          'Incomplete design')
    return rows


@contextmanager
def banks():
    with ExitStack() as stack:
        trained,sensor=stack.enter_context(s.training_bank())
        area=Path(stack.enter_context(TemporaryDirectory(prefix='refusal-control-')))
        place=roll.motor.ReleaseClient(area,*s.old.components())
        stack.callback(place.close)
        control=joint.Actors(trained.transit,place)
        check(control.identity==load(s.old.AUTH)['actor'] and trained.identity==load(s.AUTH)['actor']
              and control.identity!=trained.identity,'Actor substitution')
        yield dict(ordinary=control,refusal=trained),sensor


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
    s.jobs()
    cfg=load(PLAN)
    proof=load(sequential.RESULT)
    verify(ROOT,load(sequential.AUTH)['sources'])
    verify(ROOT,load(probe.AUTH)['sources'])
    check(cfg['design']==digest(DESIGN) and not any(cfg[k] for k in
          ('external','review','training','selection','confirmation','promotion'))
          and not STORE.exists() and not AUTH.exists() and proof['authority']==digest(sequential.AUTH)
          and proof['summary']==probe.summary(proof['records']) and proof['summary']['motivates_physical_test'],
          'No physical intervention evidence')
    rows=assign(cfg)
    with banks() as (modules,_):actors={k:v.identity for k,v in modules.items()}
    bundle=digest(serial([actors,digest(PLAN),digest(HERE/'refusal_probe.py')]))
    allocate_intervention(CYCLE,PLAN,rows,bundle,history())
    publish(SCHEDULE,dict(rows=rows))
    files=[PLAN,DESIGN,SCHEDULE,s.AUTH,s.REPLAY,ledger.signed(CYCLE),ledger.locked(s.CYCLE),
           HERE/'refusal_probe.py',HERE/'tests/test_refusal_probe.py',probe.AUTH,sequential.AUTH,
           sequential.RESULT,HERE/'release_replay.py',HERE/'release_rollin.py',HERE/'settling_practice.py']
    publish(AUTH,dict(sources=hashes(files),models=actors,bundle=bundle,created=time.time_ns(),
        role='intervention_test',external=False,selection=False,promotion=False,training=False,confirmation=False))


def jobs():
    s.jobs()
    a=load(AUTH)
    verify(ROOT,a['sources'])
    rows=load(SCHEDULE)['rows']
    check(rows==assign(load(PLAN)) and digest(serial(rows))==load(ledger.signed(CYCLE))['rows']
          and a['role']=='intervention_test','Intervention scope')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['bundle'],STORE,history())


class Refused(s.Assisted):
    """Host records the original proposal, intervention and applied target separately."""
    def __init__(self,bank,record=None):
        super().__init__(bank)
        self.record=record

    def predict(self,p,pix,arm):
        raw,key=joint.Actors.predict(self,p,pix,arm)
        if p.stage==2:
            self.original.append(raw.copy())
            if self.record is not None:self.record.write(raw.tobytes())
            raw=raw.copy()
            raw[7]=.002
            self.place.acknowledge(raw[7])
        return raw,key


def execute(env,row,f,bank,sensor):
    check(row['condition']=='refusal' and row['role']=='intervention_test','Unassigned intervention')
    record=(f/'learner.bin').open('xb',buffering=0)
    actors=Refused(bank,record)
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
    tr.info.update(source='refusal_probe',assistance=len(actors.original),engineered_control=True)
    record.close()
    check((f/'learner.bin').read_bytes()==actors.proposals().tobytes(),'Unlogged intervention')
    tr.finish(status)
    check(len(wrapper.rows)==len(tr.targets) and (not actors.started or tr.info['arrived'] is True),
          'Readback or eligibility')
    return status


def verify_trial(folder,row,authority,bank,optical):
    actors=Refused(bank)
    check(consumed(folder,row,authority),'No authorized motor start')
    cmd=load(folder/'command.json')
    info=load(folder/'outcome.json')
    m=unpack(folder/'motion.npz')
    crops=unpack(folder/'images.npz')['crops']
    u=prefix.written(folder,m)
    ws,wr=camera(folder/'start-workspace.png'),camera(folder/'start-wrist.png')
    xyz,axis=pickup_frame(ws,wr,m['q'][0])
    check(info['actor']==actors.identity==info['bundle'] and cmd['goal']==row['goal']
          and cmd['source']=='actor' and info['source']=='refusal_probe' and info['role']==row['role']
          and info['carry_variant']==row['arm']=='both' and info['arm']=='P1'
          and row['condition']=='refusal' and info['engineered_control']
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
    check(len(proposal)==info['assistance'] and proposal.tobytes()==(folder/'learner.bin').read_bytes(),
          'Learner proposal mismatch')
    place=int((m['stage']==2).sum())
    check(len(proposal) in (place,place+1),'Missing instructor')
    return dict(slot=folder.name,seal=digest(folder/'seal.json'),calls=len(log),written=len(u),
             status=info['status'],place=place,assisted=len(proposal),hold=hold)


def characterize(f,row,result):
    m=unpack(f/'motion.npz')
    ids=np.flatnonzero(m['stage']==2)
    n=len(ids)
    check(n==result['place'],'Action count')
    out=dict(result,pair=row['pair'],group=row['group'],rack=row['layout'],goal=row['goal'],
             condition=row['condition'],requested=False,opened=False,held=False,retreat_mm=None,
             finished=False)
    if not n:return out
    check(np.all(np.diff(ids)==1),'Noncontiguous action')
    q=m['q'][ids[0]:ids[-1]+2]
    raw=np.fromfile(f/'motor.bin',executor.LOG)[ids]
    check((raw['stage']==2).all(),'Actor alignment')
    proposed=raw['raw']
    if row['condition']=='refusal':
        proposed=np.fromfile(f/'learner.bin','<f4').reshape(-1,executor.FLOATS)[:n]
        check(np.array_equal(proposed[:,:7],raw['raw'][:,:7]) and
              np.array_equal(proposed[:,8:],raw['raw'][:,8:]) and
              np.all(m['targets'][ids,7:]==np.float32(.002)),'Non-jaw intervention')
    gap=q[:,7:].sum(1,dtype=np.float64)*1000.
    pos=np.array([tip_pose(x)[0][2] for x in q])*1000.
    requests=np.flatnonzero(proposed[:,7]>=.0225)
    ask=int(requests[0]) if len(requests) else None
    out.update(requested=ask is not None,first=ask,opened=bool(ask is not None and np.any(gap[ask+1:]>=45.)),
             held=bool(gap.min()>=16. and gap.max()<45.),min_gap=float(gap.min()),max_gap=float(gap.max()),
             retreat_mm=float(pos[-1]-pos.min()),finished=result['status']=='withdrawn')
    return out


def summary(records):
    pairs={}
    for r in records:
        d=pairs.setdefault(r['pair'],{})
        check(r['condition'] in ('ordinary','refusal') and r['condition'] not in d,'Duplicate arm')
        d[r['condition']]=r
    check(len(pairs)==12 and len({r['slot'] for r in records})==len(records)==24,'Missing pair')
    hits=[]
    for d in pairs.values():
        a,b=d['ordinary'],d['refusal']
        check(all(a[k]==b[k] for k in ('group','rack','goal')),'Unpaired')
        if (a['requested'] and a['opened'] and a['finished'] and b['requested'] and b['held']
            and b['finished'] and b['retreat_mm']>=20.):hits.append(b)
    parents=len({r['group'] for r in hits})
    racks=len({r['rack'] for r in hits})
    arms={}
    for k in ('ordinary','refusal'):
        sub=[r for r in records if r['condition']==k]
        arms[k]=dict(status=dict(Counter(r['status'] for r in sub)),
             **{key:sum(r[key] for r in sub) for key in
                ('calls','written','place','requested','opened','held','finished')})
    return dict(arms=arms,matched=len(hits),parents=parents,racks=racks,
                warrants_disjoint_practice=len(hits)>=6 and parents==3 and racks==2)


def worker(layout):
    check(layout in ('IO','OI'),'Invalid layout')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),banks() as (modules,sensor):
        check({k:m.identity for k,m in modules.items()}==load(AUTH)['models'],'Unverified policy')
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
            runner=execute if row['condition']=='refusal' else roll.execute
            status=runner(env,row,f,modules[row['condition']],sensor)
            book.capture(f.name,status)
            print('SIGNED',layout,i+1,len(todo),flush=True)


def audit():
    cv2.setNumThreads(1)
    rows=jobs()
    book=signed_screen()
    random.Random(22073).shuffle(rows)
    records=[]
    with banks() as (modules,sensor):
        check({k:m.identity for k,m in modules.items()}==load(AUTH)['models'],'Unverified policy')
        for i,r in enumerate(rows):
            f=STORE/r['slot']
            check(book.sources[f.name].payload==digest(f/'seal.json'),'Different execution')
            replay=verify_trial if r['condition']=='refusal' else release_replay.verify_trial
            result=replay(f,r,digest(AUTH),modules[r['condition']],sensor)
            records.append(characterize(f,r,result))
            print('VERIFIED',i+1,flush=True)
    publish(RESULT,dict(summary=summary(records),performance=False,records=records,assigned=len(rows),authority=digest(AUTH),
                        head=book.head,training=False,external=False,promotion=False))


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
