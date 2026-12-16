"""Independent replay, audience-blind RGB review and all-assignment first-attempt metrics."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import pickup_frame,tip_pose
from training.revision_v2.actuator import dispatch
from training.revision_v21 import executor,instrument
from training.revision_v21.journal import consumed
from . import joint,entry_replay,entry_audit
from .joint_register import allocations,KEY
from .events import reduce_events,SKILLS,Scope,Invocation
from .qualification import Competence,summarize
from .contracts import ROOT,OUT,REPORT,check,digest,load,publish,serial
from .registry import Registry,Source,envelope

LOCK=REPORT/'supported-motor-lock.json'
RESULT=REPORT/'supported-motor-sensor.json'
CACHE=joint.STORE/'reproduction'


def sketch(f):
    # Difference hash of the native pickup region for near-duplicate review.
    rgb=camera(f)[260:620,260:620]
    x=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(9,8),interpolation=cv2.INTER_AREA)
    return int.from_bytes(np.packbits(x[:,1:]>x[:,:-1]).tobytes(),'little')


def registry(ctx,rows):
    info=load(joint.SCHEDULE)
    book=Registry(bytes.fromhex(info['public']),info['plan'],'0'*64,info['created_ns'],
                  allocations(rows,ctx['actor']),bytes.fromhex(info['signature']))
    check(book.root==info['root'],'Signature mismatch')
    return book


def close():
    ctx,rows=joint.verify_plan()
    check(not LOCK.exists(),'Locked')
    signer=Ed25519PrivateKey.from_private_bytes(KEY.read_bytes())
    book=registry(ctx,rows)
    cases=[]
    for r in rows:
        slot=r['slot']
        f=joint.SLOTS/slot
        check(consumed(f,r,digest(joint.AUTH)),'Incomplete trial')
        blind=joint.BLIND/(slot+'.json')
        note=load(blind)
        out=load(f/'outcome.json')
        check(note['slot']==slot and note['seal']==digest(f/'seal.json') and
              note['instrument']==ctx['reviewer'] and note['status']==out['status'] and
              out['finished']<note['locked_ns'],'Unbound reviewer or clock')
        source=Source(slot,'complete' if out['status']=='withdrawn' else 'abort',
              load(f/'started.json')['started_ns'],note['locked_ns'],
              digest(serial([note['seal'],digest(blind)])),(digest(f/'start-workspace.png'),),
              (sketch(f/'start-workspace.png'),))
        stamp=time.time_ns()
        signature=signer.sign(envelope('source',book.plan,book.head,stamp,(source,)))
        book.ingest(source,stamp,signature)
        cases.append(dict(slot=slot,seal=note['seal'],blind=digest(blind),stamp=stamp,
                          signature=signature.hex(),source=source.__dict__ if hasattr(source,'__dict__') else
                          {k:getattr(source,k) for k in source.__slots__}))
    publish(LOCK,dict(cases=cases,authority=digest(joint.AUTH),head=book.head,duplicates=sorted(book.review),
                      signed_ns=time.time_ns(),role='actor_qualify',promotion=False))
    print('All RGB decisions sealed',len(rows),'near-duplicate pairs for inspection',len(book.review))


def verified():
    ctx,rows=joint.verify_plan()
    data=load(LOCK)
    book=registry(ctx,rows)
    check(data['authority']==digest(joint.AUTH) and len(data['cases'])==168,'Authorization mismatch')
    for r,x in zip(rows,data['cases'],strict=True):
        f=joint.SLOTS/r['slot']
        blind=joint.BLIND/(f.name+'.json')
        item=dict(x['source'])
        for k in ('views','sketches'):item[k]=tuple(item[k])
        signed=Source(**item)
        book.ingest(signed,x['stamp'],bytes.fromhex(x['signature']))
        check(f.name==x['slot']==signed.slot and x['seal']==digest(f/'seal.json') and
              x['blind']==digest(blind) and signed.payload==digest(serial([x['seal'],x['blind']])),
              'Source mismatch')
    check(book.head==data['head'] and sorted(map(list,book.review))==data['duplicates'],'Stale chain')
    return ctx,rows


def turns(m,info):
    last,parts=0,[]
    state=info['status']
    for j,skill in enumerate(SKILLS):
        ids=np.where(m['stage']==j)[0]
        if not len(ids):continue
        a,b=int(ids[0]),int(ids[-1]+1)
        check(a==last and len(ids)==b-a,'Inconsistent invocation order')
        done=info['boundaries'].get(('lift','arrival','withdrawal')[j])==b
        exit='finish' if done else 'abort' if state.startswith('abort') else 'incomplete'
        parts.append(Invocation(skill,a,b,exit,info['arrived'] if j==2 else None))
        last=b
    check(last+(45 if state=='withdrawn' else 0)==len(m['targets']),'Unexpected settlement')
    return parts


def termination(status):
    if status=='withdrawn':return 'withdrawn'
    if status.startswith('timeout'):return 'expired'
    if status.startswith('abort') or status=='sensor_fault':return 'abort'
    return 'abstain'


def observation(row,ctx,workers):
    f=joint.SLOTS/row['slot']
    check(consumed(f,row,digest(joint.AUTH)),'Uncharged trial')
    actors,optical,judge=workers
    actors.started=False
    m=unpack(f/'motion.npz')
    crops=unpack(f/'images.npz')['crops']
    cmd=load(f/'command.json')
    info=load(f/'outcome.json')
    note=load(joint.BLIND/(f.name+'.json'))
    check(info['actor']==actors.identity==ctx['actor'] and cmd['goal']==row['goal'] and
          info['source']==cmd['source']=='actor' and info['arm']=='P1' and
          not info['assistance'] and info['carry_variant']==row['arm'],'Actor mismatch')
    xyz,axis=pickup_frame(camera(f/'start-workspace.png'),camera(f/'start-wrist.png'),m['q'][0])
    check(np.array_equal(xyz,cmd['local']['tab_xyz']) and np.array_equal(axis,cmd['local']['tab_axis']),
          'Goal mismatch')
    actors.transit.extra=entry_replay.motor_goal(f,m,row,info,optical)
    t=info['boundaries'].get('arrival')
    if t is not None:
        x=optical('arrival',camera(f/'arrival-wrist.png'),camera(f/'arrival-workspace.png'),m['q'][t-4:t+1])
        note_gate=load(f/'admission.json')
        check(note_gate['tick']==t and x['decision']==note_gate['decision']
              and x['measurement']==note_gate['measurement']
              and x['decision']['admit'] is info['arrived'],'Handoff drift')
    if (m['stage']==2).any():check(t is not None and info['arrived'] is True,'Unadmitted placement')
    n=len(m['targets'])
    actual=np.fromfile(f/'readback.bin',np.float32).reshape(-1,9)
    expected=np.fromfile(f/'issued.bin',dtype=[('stage','i1'),('u','<f4',9)])
    check(len(m['q'])==n+1 and np.array_equal(expected['stage'],m['stage']) and
          np.array_equal(m['targets'],actual) and np.array_equal(actual,expected['u']),'Unverified write')
    raw=np.fromfile(f/'motor.bin',executor.LOG)
    packets=list(instrument.packets(f,m,info,cmd,crops))
    check(len(packets)==len(raw),'Unaccounted motor commands')
    last=-1
    first={}
    for (p,pix,applied),r in zip(packets,raw,strict=True):
        if p.stage!=last:
            last=p.stage
            count=0
            first[last]=p.tick
        y,k=actors.predict(p,pix,'P1')
        check(k==r['sha'].tobytes().hex() and np.array_equal(y,r['raw']) and p.stage==r['stage'],
              'Different decoder output')
        u,code,why,count,override=executor.guarded(p.q[-1],y,p.stage,'P1',count)
        check(not r['override'] and not override and np.array_equal(u,r['target']) and why==r['reason']
              and applied==(code!=2 and count<5) and (not applied or np.array_equal(u,actual[p.tick])),
              'Guard mismatch')
    # Replay counterfactual entry crops. Every skill resets independently.
    # No physical call is made. Fixed numeric goals and all q histories stay factual.
    actors.started=False
    response={k:0. for k in SKILLS}
    for p,pix,applied in packets:
        if p.stage==2 and p.tick>first[2]:break
        test=p.tick==first[p.stage]
        if test:p=replace(p,workspace=np.zeros_like(p.workspace),wrist=np.zeros_like(p.wrist))
        y,_=actors.predict(p,pix,'P1')
        if test and applied:
            response[SKILLS[p.stage]]=float(np.max(abs(dispatch(p.q[-1],y[:8])-actual[p.tick])))
    status=info['status']
    if status=='withdrawn':
        v=np.stack([camera(f/(k+'-'+cam+'.png')) for k in ('start','settled')
                    for cam in ('comparison','workspace')])
        prediction=judge(v)
        check(prediction.answer==note['answer'] and prediction.pixels==note['packet'] and
              np.all(actual[-45:]==actual[-46]),'RGB decision or settlement drift')
    else:check(note['answer']=='u' and note['packet'] is None,'Invented review')
    event=reduce_events(Scope(SKILLS,True),turns(m,info),m['q'],actual,termination(status),note['answer'])
    first_close=np.flatnonzero((m['stage']==0)&(m['q'][1:,7:].sum(1)<=.038))
    contact=None
    if len(first_close):
        contact=float((tip_pose(m['q'][first_close[0]+1])[0][:2]-xyz[:2])@axis*1000)
    carry=m['stage']==1
    early=bool((actual[carry,7:].sum(1)>=.045).any())
    return dict(slot=f.name,seal=note['seal'],lock=digest(LOCK),response=response,events=event.pack(),
         commands=len(raw),written=n,status=status,max_ns=int(max(raw['ns'],default=0)),early=early,
         contact=contact,reset=dict(**cmd['local'],joints=m['q'][0].tolist()))


def replay():
    cv2.setNumThreads(1)
    ctx,rows=verified()
    with joint.workers() as bank:
        for i,r in enumerate(rows):
            dest=CACHE/(r['slot']+'.json')
            if not dest.exists():publish(dest,observation(r,ctx,bank))
            result=load(dest)
            check(result['lock']==digest(LOCK) and result['slot']==r['slot'],'Stale replay')
            if i%10==0:print('Reproduced',i+1,flush=True)


def restore(row):
    from training.revision_v21.events import Event
    from .events import Outcome
    e=row['events']
    return Outcome(Scope(tuple(e['scope']['required']),e['scope']['entry_valid']),
                  *(Event(**e[k]) for k in 'LCADOHWSY'),e['visual'],e['place_entry'],tuple(e['dips']))


def summary():
    ctx,rows=verified()
    records=[]
    for r in rows:
        record=load(CACHE/(r['slot']+'.json'))
        check(record['lock']==digest(LOCK) and record['slot']==r['slot'] and
              record['seal']==digest(joint.SLOTS/r['slot']/'seal.json'),'Detached execution')
        records.append(record)
    by_rack={}
    for rack in ('IO','OI'):
        measurements={}
        lookup={}
        for arm in ('anchor','both'):
            cohort=[]
            sensitivity={k:0. for k in SKILLS}
            for r,t in zip(rows,records,strict=True):
                if r['layout']!=rack or r['arm']!=arm:continue
                for k in SKILLS:sensitivity[k]=max(sensitivity[k],t['response'][k])
                e=restore(t)
                cohort.append(Competence(r['slot'],r['group'],r['mode'],ctx['actor'],rack,tuple(r['goal']),
                     e,termination(t['status']),t['contact'],t['early'],0,0,t['max_ns'],True))
                lookup[(arm,r['match'])]=(e.Y.value,t['reset'])
            measurements[arm]=dict(metrics=summarize(cohort,sensitivity),response=sensitivity)
        pairs=[]
        limits=load(entry_audit.MATCH)['matching']
        for r in rows:
            if r['layout']==rack and r['arm']=='anchor':
                a,x=lookup[('anchor',r['match'])]
                b,y=lookup[('both',r['match'])]
                pairs.append(dict(match=r['match'],parent=r['group'],anchor=a,both=b,
                                  compatible=entry_audit.compatible(x,y,limits)))
        counts=dict(n=len(pairs),gains=sum(p['both'] is True and p['anchor'] is False and p['compatible']
              for p in pairs),losses=sum(p['anchor'] is True and p['both'] is not True for p in pairs),
              incompatible=sum(not p['compatible'] for p in pairs),
              unknown=sum(p['anchor'] is None or p['both'] is None for p in pairs))
        by_rack[rack]=dict(measurements=measurements,paired=counts,rows=pairs)
    flags=load(LOCK)['duplicates']
    passed=not flags and all(t['measurements']['both']['metrics']['screened'] and not t['paired']['losses']
                  and not t['paired']['incompatible'] for t in by_rack.values())
    publish(RESULT,dict(lock=digest(LOCK),records=records,stats=by_rack,sensor_screen=passed,
                        unresolved_similarity=flags,promotion=False,confirmation=False,assigned=len(rows),
                        commands=sum(r['commands'] for r in records),writes=sum(r['written'] for r in records)))
    print('Sensor screen',passed,'no deployment',len(records))


if __name__=='__main__':
    {'lock':close,'replay':replay,'summary':summary}[sys.argv[1]]()
