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
from . import collect as c,fit
from .collect import check,load,publish,digest,verify,serial


@dataclass(frozen=True)
class Held:
    slot:str
    draw:int
    skill:int
    data:dict
    role:str='A_valid'

    def __post_init__(self):
        t=self.data
        check(self.role=='A_valid' and self.skill in (0,1) and self.draw in range(4)
              and set(t)=={'actor','history','previous','issued','post','age','phase','visual','severe',
                            'goal','event','outcome'} and
              all(len(x)==len(self) for x in t.values()) and not t['event'][:-1].any()
              and torch.equal(t['history'][1:,-1],t['post'][:-1])
              and torch.equal(t['previous'][1:],t['issued'][:-1]),'Invalid held trajectory')

    def __len__(self):return len(self.data['age'])


def sealed():
    fit.enrollment()
    fit.locked()
    planned=c.validate()
    book=c.ledger.authorize(c.CYCLE,c.history(),use='screen')
    check(len(book.sources)==len(planned)==28 and len(book.parents)==4 and not load(c.AUTH)['training'],
          'Unclosed cohort')
    return planned,book


def motion(folder,row,source,runner):
    check(consumed(folder,row,digest(c.AUTH)) and source.payload==digest(folder/'seal.json'),'Changed trial')
    m=unpack(folder/'motion.npz')
    q,u,st,fr=m['q'],m['targets'],m['stage'],m['frames']
    n=len(u)
    cmd=load(folder/'command.json')
    out=load(folder/'outcome.json')
    check(cmd['goal']==row['goal'] and out['actor']==load(c.AUTH)['actor'] and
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
    vectors=[]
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
        if i<n:vectors.append(runner.view[0].cpu().numpy().copy())
    arrays={}
    sizes=[]
    for j in (0,1):
        sizes.append(int(sum(st==j)))
        if not sizes[-1]:continue
        lo,hi,ids,age,history,previous=control_data.align(m,j)
        goal=control_data.grasp_goal(cmd['local'],PickupV2(*cmd['goal'])) if j==0 else np.array(DEST,np.float32)
        aligned=timeline(m,log,j,goal)
        check(np.array_equal(age,aligned['x'][:,-1]),'Age mismatch')
        # No terminal outcome is used by the visual evaluation. Mark terminal evidence unavailable.
        unknown=np.full(hi-lo,-1,np.int64)
        fields=dict(actor=aligned['x'][:,:64],history=history,previous=previous,issued=aligned['u'],
            post=aligned['q1'],age=age,phase=np.arange(lo,hi)%3,visual=np.array(vectors[lo:hi]),
            severe=np.asarray(severity[lo:hi],np.int64),goal=aligned['goal'],event=aligned['e'],outcome=unknown)
        for key,val in fields.items():arrays[str(j)+key]=np.ascontiguousarray(val)
    return arrays,dict(status=out['status'],calls=len(log),writes=n,frames=len(fr),consecutive_equal=identical,
            lengths=sizes,seal=source.payload,slot=row['slot'],draw=row['draw'],role='A_valid')


def run(again):
    planned,b=sealed()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cv2.setNumThreads(1)
    runner=policy.ClosedLoop(c.roles.ACTOR)
    all_rows=[]
    for i,r in enumerate(planned):
        key=r['slot']
        file=fit.CACHE/(key+'.npz')
        arrays,info=motion(c.STORE/key,r,b.sources[key],runner)
        arrays['source']=np.array(digest(serial([info,digest(fit.LOCK)])))
        if not file.exists() and not again:
            buf=io.BytesIO()
            np.savez(buf,**arrays)
            publish(file,buf.getvalue())
        with np.load(file,allow_pickle=False) as z:
            check(set(z.files)==set(arrays) and all(np.array_equal(z[k],v) for k,v in arrays.items()),
                  'Different held sensor record')
        all_rows.append(dict(info,packet=digest(file)))
        print('REPLAY',i+1,flush=True)
    report=dict(rows=all_rows,models=digest(fit.LOCK),head=b.head,training=False)
    if again:
        existing=load(fit.INDEX)
        check(existing.pop('created')>load(fit.LOCK)['time'] and existing==report,'Different packet replay')
    else:publish(fit.INDEX,dict(report,created=time.time_ns()))


def read(skill):
    index=load(fit.INDEX)
    check(index['models']==digest(fit.LOCK) and index['created']>load(fit.LOCK)['time']
          and not index['training'],'Premature assessment')
    records=[]
    for row,r in zip(index['rows'],load(c.SCHEDULE)['rows'],strict=True):
        key=r['slot']
        path=fit.CACHE/(key+'.npz')
        check(row['slot']==key and row['draw']==r['draw'] and row['role']==r['role']=='A_valid'
              and digest(path)==row['packet'],'Packet mismatch')
        if row['lengths'][skill]<9:continue
        with np.load(path,allow_pickle=False) as z:
            info={k:v for k,v in row.items() if k!='packet'}
            check(str(z['source'])==digest(serial([info,digest(fit.LOCK)])),'Substituted future')
            a={k[1:]:torch.from_numpy(z[k]) for k in z.files if k.startswith(str(skill))}
        records.append(Held(key,row['draw'],skill,a))
    return records


if __name__=='__main__':
    check(sys.argv[1:] in (['record'],['verify']),'Unknown operation')
    run(sys.argv[1]=='verify')
