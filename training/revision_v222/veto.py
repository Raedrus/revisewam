"""Check a trailing unissued proposal. Preserve every real transition and the rejected call."""
import time
import io
import numpy as np
import torch
import cv2
from training.revision_v2.actuator import dispatch,event
from training.revision_v2 import control_data,features
from training.revision_v2.contracts import PickupV2
from training.revision_v2.dataset import timeline,RECORD
from training.revision_v2.replay import unpack,camera
from training.revision_v2.sensors import pickup_frame
from . import sources as d
from .sources import ROOT,REPORT,check,load,serial,digest,publish,hashes,verify,roles,Lineage,asdict

PLAN=REPORT/'veto-amendment.json'
RECEIPT=REPORT/'veto-receipt.json'


def replay(q,log,issued):
    n=len(issued)
    check(n>4 and len(q)==len(log)==n+1 and q.shape==(n+1,9)
          and np.isfinite(q).all() and np.isfinite(log['values']).all(),'Expected one unmatched final proposal')
    count=0
    for i,r in enumerate(log['values']):
        check(event(r[64:67])==0,'No decision after finish or abort')
        u=dispatch(q[i],r[:8])
        if i<n:check(np.array_equal(u,issued[i]),'Applied target changed')
        severe=np.max(abs(q[i,:7]+r[:7]-u[:7]))>.010 or abs(float(r[7]-u[7]))>.005
        count=count+1 if severe else 0
        check((count>=5)==(i==n),'Proposal does not reproduce the terminal veto')
    return count


def register():
    check(not any(p.exists() for p in (d.INDEX,d.RESULT,PLAN,RECEIPT)),'Late amendment')
    authority=d.auth()
    frozen=d.frozen()
    cache=list(d.CACHE.glob('*.npz'))
    remaining=[r for r in authority['diagnostic'] if r['slot']=='12c439114b249e818e81']
    check(len(remaining)==1 and len(cache)==23 and not (d.CACHE/(remaining[0]['slot']+'.npz')).exists(),
          'Unexpected restart point')
    publish(PLAN,dict(created=time.time_ns(),slot=remaining[0]['slot'],authority=digest(d.AUTH),
          models=digest(d.LOCK),existing=hashes(cache),sources=hashes([d.HERE/'veto.py',
                 d.HERE/'tests/test_veto.py',ROOT/'training/revision_v2/executor.py']),
          change='The legacy sensor adapter assumed every proposal was issued. Accept exactly one trailing limit veto only after reproducing all accepted targets and the fifth severe clamp. Keep the full charged failure and all real nine-tick windows.',
          fit=False,replacement=False,scoring_change=False))


def reconstruct():
    note=load(PLAN)
    verify(ROOT,note['sources'])
    verify(ROOT,note['existing'])
    a=d.auth()
    check(note['authority']==digest(d.AUTH) and note['models']==digest(d.LOCK) and
          d.frozen()['time']<note['created'],'Changed lock')
    r=next(r for r in a['diagnostic'] if r['slot']==note['slot'])
    folder=roles.OLD/'slots'/r['slot']
    check(digest(folder/'seal.json')==r['seal'],'Seal mismatch')
    seal=load(folder/'seal.json')
    verify(folder,{k:seal[k] for k in ('motion.npz','issued.bin','policy.bin','images.npz',
            'start-workspace.png','start-wrist.png','command.json','outcome.json','started.json')})
    start=load(folder/'started.json')
    end=load(folder/'outcome.json')
    m=unpack(folder/'motion.npz')
    log=np.fromfile(folder/'policy.bin',RECORD)
    issued=np.fromfile(folder/'issued.bin',dtype=[('stage','i1'),('target','<f4',9)])
    cmd=load(folder/'command.json')
    check(start['row']==r['row'] and start['cohort']==d.cfg()['source'] and
          cmd['goal']==r['goal'] and cmd['source']==end['source']=='actor' and
          end['actor']==d.cfg()['actor'] and not end['assistance'] and 'intervention' not in end and
          end['status']=='abort_limit_lift' and end['boundaries']=={'start':0}
          and end['ticks']==len(issued) and not m['stage'].any() and
          np.array_equal(issued['stage'],m['stage']) and np.array_equal(issued['target'],m['targets']),
          'Wrong control or event')
    pos,axis=pickup_frame(camera(folder/'start-workspace.png'),camera(folder/'start-wrist.png'),m['initial'][-1])
    check(np.array_equal(pos,cmd['local']['tab_xyz']) and np.array_equal(axis,cmd['local']['tab_axis']),
          'Changed goal localization')
    count=replay(m['q'],log,m['targets'])
    # Same indexing as the old extractor. timeline selects only applied rows [lo,hi).
    lo,hi,idx,age,hist,prior=control_data.align(m,0)
    goal=control_data.grasp_goal(cmd['local'],PickupV2(*cmd['goal']))
    aligned=timeline(m,log,0,goal)
    check(lo==0 and hi==len(issued) and np.array_equal(age,aligned['x'][:,-1]),'Age drift')
    raw=log['values'][lo:hi,:8]
    severe=(np.max(abs(hist[:,-1,:7]+raw[:,:7]-aligned['u'][:,:7]),1)>.010)|(
             abs(raw[:,7]-aligned['u'][:,7])>.005)
    previous=np.zeros(hi,np.int64)
    for i in range(1,hi):previous[i]=previous[i-1]+1 if severe[i-1] else 0
    crops=unpack(folder/'images.npz')['crops']
    idx,where=np.unique(idx,return_inverse=True)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    actor=d.old.models(roles.ACTOR)[0]
    desc,spatial=features.vision(features.dino(),control_data.views(0,crops[idx]))
    with torch.no_grad():
        v=actor.encode_vision(torch.from_numpy(desc).cuda(),torch.from_numpy(spatial).cuda()).cpu().numpy()[where]
    ctx=aligned['x'][:,56:64]
    check(np.allclose(ctx,ctx[:1],rtol=0,atol=1.e-6) and
          np.array_equal(v[1:][age[1:]>0],v[:-1][age[1:]>0]),'Changed observation')
    label=np.zeros(hi,np.int64)
    label[-1]=2
    fields=dict(actor=aligned['x'][:,:64],history=hist,previous=prior,age=age,phase=np.arange(hi)%3,
         visual=v,goal=aligned['goal'],severe=previous,issued=aligned['u'],post=aligned['q1'],
         event=aligned['e'],outcome=label)
    line=Lineage(r['slot'],r['parent'],'A_fit',start['started'],end['finished'],r['seal'])
    meta=dict(lineage=asdict(line),draw=r['draw'],goal=r['goal'])
    arrays={'0'+k:np.ascontiguousarray(value) for k,value in fields.items()}
    arrays['lock']=np.array(digest(serial([digest(d.LOCK),meta])))
    dest=d.CACHE/(r['slot']+'.npz')
    if not dest.exists():
        check(not d.INDEX.exists() and not d.RESULT.exists(),'No regeneration after access')
        buf=io.BytesIO()
        np.savez(buf,**arrays)
        publish(dest,buf.getvalue())
    with np.load(dest,allow_pickle=False) as stored:
        check(set(stored.files)==set(arrays) and all(np.array_equal(stored[k],v) for k,v in arrays.items()),
              'Held reconstruction drift')
    return dict(plan=digest(PLAN),packet=digest(dest),slot=r['slot'],applied=hi,proposals=len(log),
                final_consecutive=count,unissued=digest(log[-1].tobytes()),windows=hi-8,
                carry=False,replacement=False,fit=False)


if __name__=='__main__':
    import sys
    op=sys.argv[1:]
    if op==['register']:register()
    elif op==['record']:publish(RECEIPT,reconstruct())
    elif op==['verify']:check(reconstruct()==load(RECEIPT),'Veto audit drift')
    else:raise ValueError('Unknown operation')
