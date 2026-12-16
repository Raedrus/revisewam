"""Supplementary non-actuating GRASP and CARRY replay for all training demonstrations."""
import sys
import time
import cv2
import numpy as np
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import pickup_frame,images
from training.revision_v21 import executor,instrument
from training.revision_v21.journal import consumed
from . import clearance_demo as d,entry_replay,instruments
from .carry_client import client
from .contracts import ROOT,HERE,check,digest,load,verify,hashes,publish,publish_once

LOCK=d.DESTINATION/'upstream-replay-authority.json'
RESULT=d.DESTINATION/'upstream-replay.json'
STAGE=d.BASE/'upstream-replay'


def register():
    check(not STAGE.exists() and not LOCK.exists(),'Verification already enrolled')
    rows=d.jobs()
    files=[d.AUTH,d.SCHEDULE,HERE/'clearance_replay.py',HERE/'entry_replay.py',
           HERE/'carry_client.py',HERE/'motor.py',ROOT/'training/revision_v21/executor.py',
           ROOT/'training/revision_v21/instrument.py',ROOT/'training/revision_v2/actuator.py',
           HERE/'tests/test_clearance_replay.py']
    publish(LOCK,dict(n=len(rows),sources=hashes(files),time_ns=time.time_ns(),
                      scope='Supplemental replay of every upstream decoder call and actuator target including failures.',
                      live=False,training=False,selection=False,external=False))


def written(folder,m):
    n=len(m['targets'])
    actual=np.fromfile(folder/'readback.bin',np.float32).reshape(-1,9)
    issued=np.fromfile(folder/'issued.bin',dtype=[('stage','i1'),('target','<f4',9)])
    check(len(m['q'])==n+1 and np.array_equal(issued['stage'],m['stage']) and
          np.array_equal(actual,m['targets']) and np.array_equal(actual,issued['target']),
          'Unverified actuator command')
    return actual


def replay(row,actor,optical):
    f=d.BASE/'slots'/row['slot']
    check(consumed(f,row,digest(d.AUTH)),'Missing lease')
    m=unpack(f/'motion.npz')
    info=load(f/'outcome.json')
    cmd=load(f/'command.json')
    crops=unpack(f/'images.npz')['crops']
    u=written(f,m)
    check(cmd['goal']==row['goal'] and cmd['source']=='actor' and info['source']=='demonstration_suffix'
          and info['actor']==actor.identity==info['upstream_only']==load(d.AUTH)['actor']
          and not info['assistance'] and not info['engineered_control'],'Wrong policy')
    ws,wr=camera(f/'start-workspace.png'),camera(f/'start-wrist.png')
    xyz,axis=pickup_frame(ws,wr,m['q'][0])
    check(np.array_equal(xyz,cmd['local']['tab_xyz']) and np.array_equal(axis,cmd['local']['tab_axis'])
          and np.array_equal(images(ws,wr),crops[0]),'Altered pickup input')
    actor.extra=entry_replay.motor_goal(f,m,dict(row,arm='both'),info,optical)
    log=np.fromfile(f/'motor.bin',executor.LOG)
    current=None
    packets=(x for x in instrument.packets(f,m,info,cmd,crops) if x[0].stage in (0,1))
    for (p,pixel,applied),r in zip(packets,log,strict=True):
        if current!=p.stage:
            check((current,p.stage) in ((None,0),(0,1)),'Extra invocation')
            current=p.stage
            count=0
        raw,key=actor.predict(p,pixel,'P1')
        check(r['stage']==p.stage and key==r['sha'].tobytes().hex() and np.array_equal(raw,r['raw']),
              'Raw motor mismatch')
        target,code,why,count,override=executor.guarded(p.q[-1],raw,p.stage,'P1',count)
        check(not override and not r['override'] and why==r['reason'] and np.array_equal(target,r['target'])
              and applied==(code!=2 and count<5) and (not applied or np.array_equal(target,u[p.tick])),
              'Guard or write mismatch')
    return dict(slot=f.name,seal=digest(f/'seal.json'),authority=digest(LOCK),calls=len(log),written=len(u),
                grasp=int((m['stage']==0).sum()),carry=int((m['stage']==1).sum()),
                teacher=int((m['stage']==2).sum()),settlement=int((m['stage']==3).sum()))


def run(follow):
    cv2.setNumThreads(1)
    verify(ROOT,load(LOCK)['sources'])
    rows=d.jobs()
    with client() as actor,instruments.isolated(motor=load(d.WEIGHTS)) as optical:
        while True:
            seen=[]
            for row in rows:
                f=d.BASE/'slots'/row['slot']
                if not (f/'seal.json').exists():continue
                path=STAGE/(f.name+'.json')
                if not path.exists():
                    publish(path,replay(row,actor,optical))
                    print('REPLAY',len(seen)+1,f.name[:12],flush=True)
                record=load(path)
                check(record['authority']==digest(LOCK) and record['seal']==digest(f/'seal.json')
                      and record['slot']==f.name,'Broken replay link')
                seen.append(record)
            if len(seen)==len(rows):break
            check(follow,'Incomplete run')
            time.sleep(5)
    counts={k:sum(x[k] for x in seen) for k in ('calls','written','grasp','carry','teacher','settlement')}
    check(counts['written']==sum(counts[k] for k in ('grasp','carry','teacher','settlement')),'Missing writes')
    publish_once(RESULT,dict(assigned=len(rows),counts=counts,records=seen,authority=digest(LOCK)))
    print(counts)


if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    else:run(sys.argv[1:]==['follow'])
