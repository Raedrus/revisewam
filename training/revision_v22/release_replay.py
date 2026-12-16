"""Independent sensor reconstruction of motor practice. No labels or external scores."""
from collections import Counter
import random
import sys
import time
import cv2
import numpy as np
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import images,pickup_frame
from training.revision_v21 import executor,instrument
from training.revision_v21.journal import consumed
from . import release_rollin as roll,clearance_replay as prefix,entry_replay
from .contracts import ROOT,HERE,load,digest,hashes,verify,check,publish

LOCK=roll.REPORT/'rollin-replay-authority.json'
RESULT=roll.REPORT/'rollin-replay.json'


def register():
    rows=roll.jobs()
    check(not RESULT.exists() and not roll.STORE.exists(),'Must precede motor practice')
    files=[roll.AUTH,roll.PLAN,roll.SCHEDULE,HERE/'clearance_replay.py',HERE/'release_replay.py',
           HERE/'entry_replay.py',ROOT/'training/revision_v21/instrument.py']
    publish(LOCK,dict(sources=hashes(files),n=len(rows),seed=22044,time_ns=time.time_ns(),
            external=False,role='actor_rollin_fit',replay='All starts, shuffled episodes, ordered within episode'))


def verify_trial(folder,row,authority,actors,optical):
    check(consumed(folder,row,authority),'No authorized motor start')
    cmd=load(folder/'command.json')
    info=load(folder/'outcome.json')
    m=unpack(folder/'motion.npz')
    crops=unpack(folder/'images.npz')['crops']
    u=prefix.written(folder,m)
    ws,wr=camera(folder/'start-workspace.png'),camera(folder/'start-wrist.png')
    xyz,axis=pickup_frame(ws,wr,m['q'][0])
    check(info['actor']==actors.identity==info['bundle'] and cmd['goal']==row['goal']
          and cmd['source']==info['source']=='actor' and info['role']==row['role']
          and info['carry_variant']==row['arm']=='both' and info['arm']=='P1'
          and not info['assistance'] and not info['engineered_control']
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
    return dict(slot=folder.name,seal=digest(folder/'seal.json'),calls=len(log),written=len(u),
                status=info['status'],grasp=int((m['stage']==0).sum()),carry=int((m['stage']==1).sum()),
                place=int((m['stage']==2).sum()),hold=hold,invoked=actors.started)


def run():
    cv2.setNumThreads(1)
    lock=load(LOCK)
    verify(ROOT,lock['sources'])
    rows=roll.jobs()
    book=roll.ledger.authorize(roll.CYCLE,(roll.ledger.authorize(roll.signed.CYCLE),))
    random.Random(lock['seed']).shuffle(rows)
    with roll.bank(*roll.components()) as (actors,optical):
        check(actors.identity==load(roll.AUTH)['actor'],'Wrong ensemble')
        records=[]
        for row in rows:
            check(digest(roll.STORE/row['slot']/'seal.json')==book.sources[row['slot']].payload,'Source substitution')
            value=verify_trial(roll.STORE/row['slot'],row,digest(roll.AUTH),actors,optical)
            records.append(value)
            print('REPLAY',len(records),value['status'],flush=True)
    counts={k:sum(v[k] for v in records) for k in ('calls','written','grasp','carry','place','hold','invoked')}
    check(counts['written']==sum(counts[k] for k in ('grasp','carry','place','hold')),'Missing writes')
    publish(RESULT,dict(authority=digest(LOCK),head=book.head,assigned=len(rows),records=records,
           counts=counts,status=dict(Counter(r['status'] for r in records)),promotion=False))
    print(counts)


if __name__=='__main__':
    {'register':register,'run':run}[sys.argv[1]]()
