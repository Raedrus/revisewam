"""Read fresh validation trajectories only after the last predictor is frozen."""
from dataclasses import dataclass
import io
import sys
import time
import cv2
import torch
import numpy as np
from training.revision_v2 import policy,control_data,features,actuator
from training.revision_v2.contracts import ControlV2,PickupV2,DEST
from training.revision_v2.sensors import images,pickup_frame
from training.revision_v2.replay import unpack,camera
from training.revision_v2.dataset import timeline,RECORD
from training.revision_v21.journal import consumed
from . import collect as c,port,targets,model
from .common import *
from training.world_model.models_v2 import PandaFK
from training.revision_v22.entry_audit import compatible

RAW=REPORT/'evidence.json'


def receipts(folder,j,i,wire,raw,call,issued,expected,shadow):
    file=folder/f'forecast-{j}.json'
    note=load(file)
    receipt=folder/f'dispatch-{j}.json'
    dispatch=load(receipt)
    value=note['value']
    check(note['tick']==i and digest(file)==expected[file.name]==dispatch['forecast']
          and load(folder/'started.json')['started_ns']<note['issued_ns']<dispatch['proposal_requested_ns']
          and dispatch['actor_input']==call['signature'].tobytes().hex()
          and dispatch['first_action']==digest(raw[:8].tobytes())
          and value['model']==digest(LOCK) and value['observation']==digest(wire)
          and np.allclose(raw[88:],value['entry'],rtol=0,atol=2e-5),'Causal binding')
    if i<len(issued):
        w=load(folder/f'write-{j}.json')
        check(w['proposal']==digest(receipt) and w['intent']==digest(folder/'command.json')
              and dispatch['proposal_requested_ns']<w['before_ns']<load(folder/'outcome.json')['finished']
              and w['target']==issued[i].tolist(),'Write timing')
    check(serial(shadow(wire))==serial(value),'Independent forecast changed')
    return value


def motion(folder,row,source,runner,expected_lock,shadow,fk):
    check(consumed(folder,row,digest(MOTION)) and source.payload==digest(folder/'seal.json'),'Changed trial')
    m=unpack(folder/'motion.npz')
    q,u,st,fr=m['q'],m['targets'],m['stage'],m['frames']
    n=len(u)
    cmd=load(folder/'command.json')
    out=load(folder/'outcome.json')
    check(cmd['goal']==row['goal'] and out['actor']==cfg()['actor'] and
          cmd['source']==out['source']=='actor' and not out['assistance'] and 'intervention' not in out
          and out['ticks']==n and 'withdrawal' not in out['boundaries'] and
          q.shape==(n+1,9) and (st==np.sort(st)).all() and np.isin(st,[0,1]).all()
          and np.array_equal(q[0],m['initial'][-1]),'Wrong trial')
    sent=np.fromfile(folder/'issued.bin',dtype=[('stage','i1'),('target','<f4',9)])
    actual=np.fromfile(folder/'readback.bin',dtype='<f4').reshape(-1,9)
    check(np.array_equal(st,sent['stage']) and np.array_equal(u,sent['target']) and
          np.array_equal(u,actual),'Actuator receipt')
    log=np.fromfile(folder/'policy.bin',RECORD)
    crops=unpack(folder/'images.npz')['crops']
    bound=out['boundaries']
    expected=sorted(set(range(0,n+1,3))|set(bound.values()))
    check(len(log) in (n,n+1) and fr.tolist()==expected and crops.shape==(len(fr),4,128,128,3)
          and crops.dtype==np.uint8 and (np.ptp(crops.reshape(len(fr),-1),axis=1)>0).all(),'Missing or black capture')
    for name,tick in bound.items():
        ws,wr=[camera(folder/(name+'-'+side+'.png')) for side in ('workspace','wrist')]
        check(np.array_equal(images(ws,wr),crops[np.searchsorted(fr,tick)]),'Changed boundary')
        if name=='start':
            pos,axis=pickup_frame(ws,wr,q[0])
            check(np.array_equal(pos,cmd['local']['tab_xyz']) and np.array_equal(axis,cmd['local']['tab_axis']),
                  'Different localization')
    identical={str(j):int(sum(np.array_equal(a,b) for a,b in zip(crops[:-1,j],crops[1:,j]))) for j in range(4)}
    hist=np.concatenate((m['initial'][:-1],q))
    prior=np.concatenate((m['rest'][None],u))
    forecasts={}
    severity=[]
    stage=None
    for i,logrow in enumerate(log):
        j=int(st[i]) if i<n else (1 if 'lift' in bound else 0)
        if stage!=j:
            check((stage,j) in ((None,0),(0,1)) and i==bound[('start','lift')[j]],'Changed invocation')
            stage,count=j,0
            pixels=features.wrist_points(camera(folder/(('start','lift')[j]+'-wrist.png')))
            goal=control_data.grasp_goal(cmd['local'],PickupV2(*cmd['goal'])) if not j else np.array(DEST,np.float32)
        k=np.searchsorted(fr,i,side='right')-1
        ia,ib=((0,1),(1,2))[j]
        packet=ControlV2(hist[i:i+5],prior[i],crops[k,ib],crops[k,ia],i,int(fr[k]),j,goal)
        check(digest(policy.pack(packet,pixels))==logrow['signature'].tobytes().hex(),'Actor input drift')
        raw=runner.step(packet,pixels)
        check(np.array_equal(raw,logrow['values']),'Isolated actor replay drift')
        proposed=actuator.dispatch(q[i],raw[:8])
        event=actuator.event(raw[64:67])
        severe=(np.max(abs(q[i,:7]+raw[:7]-proposed[:7]))>.010 or abs(float(raw[7]-proposed[7]))>.005)
        severity.append(count)
        count=count+1 if severe else 0
        check((event==2 or count>=5)==(i==n) and (i==n or np.array_equal(proposed,u[i])),'Guard mismatch')
        if i==bound[('start','lift')[j]]:
            wire=port.request(packet,pixels,cmd['local'])
            forecasts[str(j)]=receipts(folder,j,i,wire,raw,logrow,u,expected_lock,shadow)

    check(len(forecasts)==len(expected_lock) and '0' in forecasts,'Missing forecast')
    stages={}
    for j,name in enumerate(('lift','arrival')):
        if str(j) not in forecasts:continue
        ids=np.flatnonzero(st==j)
        obs=targets.measurement(folder,name,q)
        z=dict(ticks=len(ids),measurement=obs)
        if len(ids):
            check(np.all(np.diff(ids)==1),'Interleaved policy')
            actual=q[np.r_[ids,ids[-1]+1]]
            z.update(events=model.timing(torch.from_numpy(actual),fk,j),
                     terminal=np.r_[log['values'][ids[-1],88:],actual[-1]].tolist())
        stages[str(j)]=z
    return dict(slot=folder.name,draw=row['draw'],goal=row['goal'],index=row['index'],
          seal=source.payload,status=out['status'],reset=dict(cmd['local'],joints=q[0].tolist()),
          calls=len(log),writes=n,frames=len(fr),identical=identical,forecasts=forecasts,stages=stages)


def run(again):
    check(BLIND.exists() and RAW.exists()==again,'Missing or repeated stage')
    from .interruption import KEY,verify_recovery,RECORD
    verify_recovery()
    plan=c.ready()
    b=c.ledger.authorize(CYCLE,c.history(),use='screen')
    lock=load(BLIND)
    check(lock['interruption']==digest(RECORD),'No recovery receipt')
    check(lock['authority']==digest(MOTION) and lock['head']==b.head and
          set(lock['rows'])==set(b.sources) and lock['closed']>max(x.finished for x in b.sources.values()),
          'Open cohort')
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    runner=policy.ClosedLoop(c.roles.ACTOR)
    results=[]
    fk=PandaFK()
    with port.forecaster() as shadow:
        for i,r in enumerate(plan):
            k=r['slot']
            if k==KEY:
                check(i==0 and b.sources[k].state=='interrupted' and lock['rows'][k]=={},'Unexpected missing anchor')
                results.append(dict(slot=k,draw=r['draw'],goal=r['goal'],index=0,seal=b.sources[k].payload,
                    status='interrupted',reset=None,calls=0,writes=0,frames=1,identical={},forecasts={},stages={},
                    matched=False,strict=False,available_match=False,available_strict=False))
                continue
            results.append(motion(STORE/k,r,b.sources[k],runner,lock['rows'][k],shadow,fk))
            print('VERIFIED',i+1,len(plan),flush=True)
    limits=load(c.MATCH)['matching']
    for row in results:
        sib=[r for r in results if r['draw']==row['draw']]
        check(len(sib)==7 and sib[0]['index']==0,'Missing anchor')
        if row['slot']==KEY:continue
        complete=sib[0]['slot']!=KEY
        seen=[r for r in sib if r['slot']!=KEY]
        row['available_match']=compatible(seen[0]['reset'],row['reset'],limits)
        row['available_strict']=all(compatible(r['reset'],row['reset'],limits) for r in seen)
        row['matched']=complete and row['available_match']
        row['strict']=complete and row['available_strict']
    proof=dict(rows=results,lock=digest(BLIND),models=digest(LOCK),external=False,promotion=False)
    if again:check(serial(proof)==serial(load(RAW)),'Audit drift')
    else:publish(RAW,proof)


if __name__=='__main__':
    check(sys.argv[1:] in (['verify'],['record']),'Unknown operation')
    run(sys.argv[1]=='verify')
