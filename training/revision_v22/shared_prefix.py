"""M2 physical isolation only. Fresh learned source and one charged command-playback sibling."""
from collections import Counter
from dataclasses import asdict
from .registry import Allocation,Registry,envelope,authenticate
from pathlib import Path
import os
import sys
import random
import shutil
import time
import traceback
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from training.revision_v2.contracts import DEST,TICKS,PickupV2,ControlV2
from training.revision_v2.collect import lease
from training.revision_v2.replay import camera,unpack
from training.revision_v2.features import wrist_points
from training.revision_v2.sensors import tip_pose,pickup_frame
from training.revision_v2.feedback import lift_ok
from training.revision_v21 import contrast_collect,executor,instrument
from training.revision_v21.recovery import host_available
from training.revision_v21.journal import claim,consumed
from . import release_qualify as q,release_ledger as ledger,release_rollin as roll,release_replay as replay
from . import joint,joint_audit,reviewer,lip_audit,clearance_replay
from .events import Scope,SKILLS,reduce_events
from .contracts import ROOT,HERE,OUT,DESIGN,digest,hashes,verify,load,serial,check,publish
from .response import Logged

CYCLE='matched-place'
PLAN=ROOT/'plans/revision-v22-shared-prefix.json'
REPORT=q.REPORT
STORE=OUT/'matched-place'
SCHEDULE=REPORT/'matched-assignments.json'
AUTH=REPORT/'matched-authority.json'
RESULT=REPORT/'matched-sensors.json'


def history():
    prior=q.history()
    book=ledger.authorize(q.CYCLE,prior,use='screen')
    check(book.head==load(q.LOCK)['head'] and load(q.RESULT)['lock']==digest(q.LOCK),'Invalid history')
    return (*prior,book)


def allocate(cfg):
    check(cfg['role']=='intervention_test' and cfg['trials']==48 and cfg['parents']==4 and
          cfg['goals']==[[-12,13],[0,13],[22,13]],'Changed intervention')
    rng=random.Random(cfg['seed']+1)
    rows=[]
    paths=(roll.SCHEDULE,q.valid.SCHEDULE,q.SCHEDULE)
    for i,(jitter,g) in enumerate(roll.new_groups(cfg['seed'],4,paths)):
        for j,rack in enumerate(('IO','OI')):
            cells=list(enumerate(cfg['goals']))
            rng.shuffle(cells)
            for k,goal in cells:
                pair=digest(serial([g,rack,goal]))
                source=digest(serial([pair,'learned']))
                for b in (0,1):
                    slot=source if b==0 else digest(serial([pair,'playback']))
                    rows.append(dict(slot=slot,source=source,group=g,layout=rack,jitter=jitter,pair=pair,
                            goal=goal,mode='flat2',gap=16,arm='both',policy=q.ARMS[(i+j+k+b)%2],
                            playback=bool(b),role='intervention_test'))
    check(len({r['slot'] for r in rows})==48 and set(Counter(r['pair'] for r in rows).values())=={2},
          'Incomplete assignment')
    return rows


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
    prior=history()
    q.jobs()
    cfg=load(PLAN)
    check(not STORE.exists() and not AUTH.exists() and cfg['design']==digest(DESIGN)
          and not any(cfg[k] for k in ('training','selection','promotion','confirmation','external')),
          'Intervention only')
    rows=allocate(cfg)
    actor=digest(serial(load(q.AUTH)['models']))
    allocate_intervention(CYCLE,PLAN,rows,actor,prior)
    publish(SCHEDULE,dict(rows=rows))
    files=[PLAN,DESIGN,SCHEDULE,q.AUTH,q.RESULT,q.LOCK,ledger.signed(CYCLE),ledger.locked(q.CYCLE),
           HERE/'shared_prefix.py',HERE/'tests/test_shared_prefix.py',HERE/'lip_audit.py',
           HERE/'release_ledger.py',HERE/'clearance_replay.py']
    publish(AUTH,dict(actor=actor,sources=hashes(files),role='intervention_test',training=False,
                       promotion=False,confirmation=False,external=False,created_ns=time.time_ns()))


def jobs():
    q.jobs()
    verify(ROOT,load(AUTH)['sources'])
    rows=load(SCHEDULE)['rows']
    check(rows==allocate(load(PLAN)),'Changed assignment')
    return rows


def recorder(rows):
    return ledger.Recorder(CYCLE,PLAN,rows,load(AUTH)['actor'],STORE,history())


def prefix(m):
    n=int(np.isin(m['stage'],(0,1)).sum())
    check(np.all(m['stage'][:n]<=1) and np.all(m['stage'][n:]>=2),'Non-contiguous prefix')
    return n


def place(tr,actors):
    pixel=wrist_points(tr.views[1])
    tr.stage=2
    count=0
    with (tr.folder/'suffix.bin').open('xb',buffering=0) as log:
        for _ in range(TICKS[2]):
            tick=len(tr.targets)
            frame=tr.rgb[-1]
            packet=ControlV2(np.stack(tr.q[-5:]),tr.targets[-1],frame[2],frame[3],tick,tr.frames[-1],2,
                             np.asarray(DEST,np.float32))
            start=time.monotonic_ns()
            raw,key=actors.predict(packet,pixel,'P1')
            elapsed=time.monotonic_ns()-start
            u,code,reason,count,override=executor.guarded(tr.q[-1],raw,2,'P1',count)
            log.write(bytes.fromhex(key)+elapsed.to_bytes(8,'little')+raw.tobytes()+
                      bytes((2,reason,override))+u.tobytes())
            if reason&executor.ABORT:return 'abort_withdrawal'
            if reason&executor.LIMIT:return 'abort_limit_withdrawal'
            tr.step(u)
            if code==1:
                tr.boundary('withdrawal')
                return 'withdrawn'
    tr.boundary('timeout')
    return 'timeout_withdrawal'


def branch(tr,m,source,actors,optical):
    n=prefix(m)
    b=source['boundaries']
    for i in range(n):
        tr.stage=int(m['stage'][i])
        u=m['targets'][i]
        if not lip_audit.within(tr.q[-1],u):return 'command_limit'
        tr.step(u)
        if i+1==b.get('lift'):
            contrast_collect.Trace.boundary(tr,'lift')
            if not lift_ok(tr.q[-1]):return 'lift_failed'
    if 'arrival' not in b:return 'source_unavailable'
    check(b['arrival']==n,'Missing handoff')
    contrast_collect.Trace.boundary(tr,'arrival')
    value=optical('arrival',tr.views[1],tr.views[0],np.stack(tr.q[-5:]))
    publish(tr.folder/'admission.json',dict(value,tick=n,issued_ns=time.time_ns()))
    tr.info['arrived']=value['decision']['admit']
    if tr.info['arrived'] is not True:return 'unadmitted'
    actors.place.features=value['measurement']['parameters'][:6]
    return place(tr,actors)


def playback(env,row,f,actors,optical,book):
    src=STORE/row['source']
    check(src.name!=f.name and book.sources[src.name].payload==digest(src/'seal.json'),'Unverified prefix')
    verify(src,load(src/'seal.json'))
    m=unpack(src/'motion.npz')
    info=load(src/'outcome.json')
    tr=joint.JointTrace(Logged(env),f,env.prepare(row),'command_playback')
    tr.actual=(f/'readback.bin').open('xb',buffering=0)
    xyz,axis=pickup_frame(*tr.views,tr.q[0])
    tr.local=dict(tab_xyz=xyz,tab_axis=axis)
    tr.goal=PickupV2(*row['goal'])
    tr.intent()
    tr.info.update(role=row['role'],actor=actors.identity,paired_source=src.name,
                   assisted_prefix=True,upstream_count=prefix(m))
    actors.started=False
    actors.place.features=None
    status=branch(tr,m,info,actors,optical)
    tr.finish(status)
    return status


def worker(layout):
    check(layout in ('IO','OI'),'Unknown rack')
    rows=jobs()
    book=recorder(rows)
    todo=[r for r in rows if r['layout']==layout and r['slot'] not in book.book.sources]
    if not todo:return
    cv2.setNumThreads(1)
    Path('/proc/self/oom_score_adj').write_text('850')
    with lease(1),q.workers() as (models,optical,_):
        check(digest(serial({a:m.identity for a,m in models.items()}))==load(AUTH)['actor'],'Wrong models')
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
            selected=models[row['policy']]
            status=(playback(env,row,f,selected,optical,book.book) if row['playback'] else
                    roll.execute(env,row,f,selected,optical))
            book.capture(f.name,status)
            print('DIAGNOSTIC',layout,i+1,len(todo),status,flush=True)


def check_playback(f,row,m,info,actors,optical):
    src=STORE/row['source']
    original=unpack(src/'motion.npz')
    n=prefix(m)
    u=clearance_replay.written(f,m)
    check(info['source']=='command_playback' and info['assisted_prefix'] and info['paired_source']==src.name
          and actors.identity==info['actor'] and n<=prefix(original) and
          np.array_equal(m['stage'][:n],original['stage'][:n]) and np.array_equal(u[:n],original['targets'][:n]),
          'Substituted prefix')
    t=info['boundaries'].get('arrival')
    if t is None:
        check(not (m['stage']==2).any(),'Invalid suffix')
        return 0
    check(n==prefix(original)==t,'Different prefix length')
    obs=optical('arrival',camera(f/'arrival-wrist.png'),camera(f/'arrival-workspace.png'),m['q'][t-4:t+1])
    gate=load(f/'admission.json')
    check(gate['tick']==t and all(gate[k]==obs[k] for k in ('measurement','decision'))
          and obs['decision']['admit'] is info['arrived'],'Changed entry')
    if not info['arrived']:
        check(n==len(u) and not (f/'suffix.bin').exists(),'Unadmitted motion')
        return 0
    actors.started=False
    actors.place.features=obs['measurement']['parameters'][:6]
    count=0
    items=instrument.packets(f,m,info,load(f/'command.json'),unpack(f/'images.npz')['crops'])
    log=np.fromfile(f/'suffix.bin',executor.LOG)
    for (p,pix,on),r in zip((item for item in items if item[0].stage==2),log,strict=True):
        raw,key=actors.predict(p,pix,'P1')
        target,code,why,count,override=executor.guarded(p.q[-1],raw,2,'P1',count)
        check(not override and not r['override'] and r['stage']==2 and key==r['sha'].tobytes().hex()
              and np.array_equal(raw,r['raw']) and np.array_equal(target,r['target']) and why==r['reason']
              and on==(code!=2 and count<5) and (not on or np.array_equal(u[p.tick],target)),
              'Suffix did not reproduce')
    check(len(log)>0,'No PLACE query')
    return len(log)


def observe(row,book,models,optical,judge):
    f=STORE/row['slot']
    check(book.sources[f.name].payload==digest(f/'seal.json') and consumed(f,row,digest(AUTH)),'Broken charge')
    m=unpack(f/'motion.npz')
    info=load(f/'outcome.json')
    actor=models[row['policy']]
    if row['playback']:calls=check_playback(f,row,m,info,actor,optical)
    else:calls=replay.verify_trial(f,row,digest(AUTH),actor,optical)['calls']
    result=q.read_rgb(f,info['status'],judge)
    status=joint_audit.termination(info['status'])
    event=reduce_events(Scope(SKILLS,True),joint_audit.turns(m,info),m['q'],m['targets'],status,result['answer'])
    value=dict(slot=f.name,policy=row['policy'],replayed_prefix=row['playback'],seal=book.sources[f.name].payload,
               status=info['status'],answer=result['answer'],packet=result['packet'],calls=calls,
               prefix=digest(m['targets'][:prefix(m)].tobytes()),prefix_count=prefix(m),written=len(m['targets']),
               clear=event.W.value is True,completion=event.Y.value,entry=None)
    if info.get('arrived') is True:
        t=info['boundaries']['arrival']
        gate=load(f/'admission.json')
        xyz,R,_=tip_pose(m['q'][t])
        value['entry']=dict(p=gate['measurement']['parameters'][:6],xyz=(xyz*1000).tolist(),rot=R.tolist(),
               gap=float(m['q'][t,7:].sum(dtype=np.float64)*1000),joints=digest(m['q'][t-4:t+1].tobytes()),
               camera=[digest(f/('arrival-'+k+'.png')) for k in ('workspace','wrist')])
    return value


def compare(a,b):
    same=a['prefix']==b['prefix'] and a['prefix_count']==b['prefix_count']
    if not (a['entry'] and b['entry']):
        return dict(prefix=same,comparable=False)
    l,r=a['entry'],b['entry']
    def delta(R,S):return float(np.rad2deg((R*S.inv()).magnitude()))
    def attitude(x):return Rotation.from_euler('ZYX',x['p'][3:6],degrees=True)
    xy=float(np.linalg.norm(np.subtract(l['p'][:3],r['p'][:3])))
    tilt=delta(attitude(l),attitude(r))
    tip=float(np.linalg.norm(np.subtract(l['xyz'],r['xyz'])))
    angle=delta(Rotation.from_matrix(l['rot']),Rotation.from_matrix(r['rot']))
    gap=abs(l['gap']-r['gap'])
    return dict(prefix=same,exact_joints=l['joints']==r['joints'],exact_cameras=l['camera']==r['camera'],
                centre_mm=xy,rotation_deg=tilt,tip_mm=tip,tip_rotation_deg=angle,gap_mm=gap,
                comparable=bool(same and xy<=.5 and tilt<=1 and tip<=.5 and angle<=.5 and gap<=.2))


def summarize(rows,records):
    cells={}
    pairs=[]
    for source,sibling in zip(rows[::2],rows[1::2],strict=True):
        check(source['source']==sibling['source']==source['slot'] and source['pair']==sibling['pair']
              and source['goal']==sibling['goal'] and source['group']==sibling['group']
              and source['layout']==sibling['layout'] and not source['playback'] and sibling['playback'],
              'Incorrect pair')
        arms={v['policy']:records[v['slot']] for v in (source,sibling)}
        a,b=arms['original'],arms['candidate']
        item=dict(pair=source['pair'],group=source['group'],layout=source['layout'],goal=source['goal'],
                  original=a['completion'],candidate=b['completion'],deltas=compare(a,b))
        pairs.append(item)
        key=item['layout']+' '+str(item['goal'])
        cells.setdefault(key,[]).append(item)
    table={}
    for k,values in cells.items():
        check(len(values)==len({v['group'] for v in values})==4,'Incomplete paired group')
        close=[v for v in values if v['deltas']['comparable']]
        losses=sum(v['original'] is True and v['candidate'] is False for v in close)
        table[k]=dict(n=len(values),prefix=sum(v['deltas']['prefix'] for v in values),comparable=len(close),
            exact_joints=sum(v['deltas'].get('exact_joints',False) for v in values),
            exact_camera=sum(v['deltas'].get('exact_cameras',False) for v in values),
            assigned_wins={a:sum(v[a] is True for v in values) for a in q.ARMS},
            assigned_unknown={a:sum(v[a] is None for v in values) for a in q.ARMS},
            assigned_lost=sum(v['original'] is True and v['candidate'] is not True for v in values),
            close_gains=sum(v['candidate'] is True and v['original'] is False for v in close),
            close_unknown=sum(v['original'] is None or v['candidate'] is None for v in close),
            close_losses=losses,repeatable=losses>=2,adequate=len(close)>=3)
    return table,pairs


def audit():
    rows=jobs()
    book=signed_screen()
    cv2.setNumThreads(1)
    order=rows.copy()
    random.Random(2269).shuffle(order)
    records={}
    with q.workers() as (models,optical,judge):
        check(digest(serial({a:m.identity for a,m in models.items()}))==load(AUTH)['actor'],'Changed actor')
        for r in order:
            records[r['slot']]=observe(r,book,models,optical,judge)
            print('REPRODUCED',len(records),flush=True)
    table,pairs=summarize(rows,records)
    publish(RESULT,dict(authority=digest(AUTH),head=book.head,assigned=len(rows),cells=table,pairs=pairs,
                records=records,training=False,selection=False,promotion=False,external=False,qualification=False))
    print(table)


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
