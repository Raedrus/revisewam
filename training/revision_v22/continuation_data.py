"""Causal practice cache. Model inputs contain no instructor phase, schedule, or visual grade."""
from io import BytesIO
import numpy as np
import torch
from training.revision_v2.features import robot,vision
from training.revision_v2.policy import tensor
from training.revision_v2.contracts import DEST
from training.revision_v2.replay import unpack
from training.revision_v21.executor import LOG,FLOATS
from training.revision_v21.events import OpeningMemory
from . import continuation as study,coord_data as data
from .release_actor import predicted_frame
from .contracts import check,load,verify,digest,publish

PREFIX,WAIT,DWELL,WITHDRAW,ABORT=range(5)


def supervision(ticks,q,previous,labels):
    """The observed actuator history determines the response, never the requested teaching target."""
    n=len(ticks)
    check(n>0 and q.shape==previous.shape==(n,9) and np.all(np.diff(ticks)==1) and
          len(labels)<=n and np.array_equal(labels['tick'],ticks[n-len(labels):]),'Inconsistent prefix')
    events=np.full((n,8),-100,np.int64)
    mask=np.zeros((n,8),bool)
    chunk=np.zeros((n,8,8),np.float32)
    phase=np.zeros(n,np.int64)
    opened=np.zeros(n,bool)
    memory=OpeningMemory()
    offset=n-len(labels)
    for i in range(n):
        if i>0:memory.step(*(x[7:].sum(dtype=np.float64) for x in (q[i-1],previous[i],q[i])))
        opened[i]=memory.opened_once
        if i<offset:continue
        row=labels[i-offset]
        event=int(row['event'])
        check(event in (0,1,2) and (event==0 or i==n-1) and bool(row['motion'])==(event!=2),
              'Bad censoring')
        events[i,0]=event
        if event==2:
            phase[i]=ABORT
            check(not row['desired'].any(),'Invented abort target')
            continue
        name=row['phase'].decode()
        check(name in ('request','dwell','withdraw','finish') and (event==1)==(name=='finish') and
              (name not in ('withdraw','finish') or opened[i]),'Premature instructor withdrawal')
        phase[i]=WITHDRAW if name in ('withdraw','finish') else DWELL if opened[i] else WAIT
        u=row['desired']
        check(np.isfinite(u).all() and (u[7:]==np.float32(.04)).all(),'Missing unmodified opening')
        mask[i,0]=True
        chunk[i,0,:7]=u[:7]-q[i,:7]
        chunk[i,0,7]=u[7]
    return dict(mask=mask,events=events,chunk=chunk,opened=opened,phase=phase)


def raw_prefix(folder,log,ticks,labels):
    """Recover all genuine PLACE outputs, including the pre-intervention proposal."""
    source=log['raw'][ticks[:len(ticks)-len(labels)]].copy()
    packet=(folder/'trigger.bin').read_bytes()
    if len(labels):
        check(len(packet)==32+4*FLOATS,'Missing learner proposal')
        item=np.frombuffer(packet[32:],'<f4')
        check(np.isfinite(item).all() and item[7]>=.0225,'Not a full opening proposal')
        return np.concatenate([source,item[None]],axis=0)
    check(not packet,'Unexpected policy record')
    return source


@torch.no_grad()
def trajectory(folder,models,frame_model,backbone):
    # A sealed source is verified by its caller. Read only motor, image, and optical data.
    log=np.fromfile(folder/'motor.bin',LOG)
    ticks=np.flatnonzero(log['stage']==2)
    if not len(ticks):return None
    labels=np.fromfile(folder/'supervision.bin',study.SUPERVISION)
    original=raw_prefix(folder,log,ticks,labels)
    m=unpack(folder/'motion.npz')
    shots=unpack(folder/'images.npz')['crops']
    q=m['q'][ticks]
    check(ticks[0]>=4 and ticks[-1]<=len(m['targets']),'Unaligned motor observations')
    previous=m['targets'][ticks-1]
    receipt=load(folder/'admission.json')
    check(receipt['tick']==ticks[0] and receipt['decision']['admit'] is True,'Ineligible entry')
    optical=predicted_frame(frame_model,receipt['measurement']['parameters'][:6],
                            np.asarray(DEST,np.float32))
    xyz,j,pinv=map(np.stack,zip(*(robot(row) for row in q)))
    pixel=None  # PLACE context uses only the measured entry and the public goal.
    ctx=models[0].context(pixel,tensor(xyz[:1]),tensor(DEST)[None])
    items=supervision(ticks,q,previous,labels)
    records=[]
    hidden=[None]*3
    visible=None
    for i,tick in enumerate(ticks):
        idx=int(np.searchsorted(m['frames'],tick,side='right'))-1
        age=int(tick-m['frames'][idx])
        check(idx>=0 and 0<=age<3 and (i or age==0),'Stale image')
        if age==0:
            desc,spatial=vision(backbone,shots[idx,[3,2]][None])
            visible=models[0].encode_vision(tensor(desc),tensor(spatial))
        args=(tensor(q[i])[None,None],tensor(previous[i])[None,None],tensor(xyz[i])[None,None],
              tensor(xyz[i]-xyz[max(i-1,0)])[None,None],tensor(q[i]-m['q'][tick-1])[None,None],
              tensor([[age]]),visible[:,None],ctx[:,None],tensor([[0.]]))
        states=[]
        for k,model in enumerate(models):
            value,hidden[k]=model.observe(*args,hidden[k])
            states.append(value[0,0])
        records.append(torch.stack(states))
    b=torch.stack(records)
    n=len(original)
    check(torch.equal(b[:n],tensor(original[:,88:280]).reshape(n,3,64)),
          'Reconstructed GRU or measured history differs')
    items.update(j=j,pinv=pinv,frame=np.repeat(optical[None],len(ticks),0),z=xyz[:,2].copy())
    x={k:torch.as_tensor(v,device=b.device) for k,v in items.items()}
    x['b']=b
    outputs=[data.predict(m,x,i,slice(None)) for i,m in enumerate(models)]
    a,e,z=[torch.stack([r[j][:,0] for r in outputs],1) for j in range(3)]
    old=tensor(original)
    check((a[:n].mean(1)-old[:,:8]).abs().max()<=.0001 and
          torch.equal(data.decision(e[:n].mean(1)),data.decision(old[:,64:67])) and
          torch.equal(a[:n].mean(1)[:,7]>=.0225,old[:,7]>=.0225),'Different learner command')
    x.update(prior=a,old_event=e,opening_logit=z)
    return {k:v.contiguous().cpu() for k,v in x.items()}


def store(path,x):
    buf=BytesIO()
    torch.save(x,buf)
    publish(path,buf.getvalue())


def cache(source,manifest,folder,models,frame,backbone=None,write=False):
    parts=[]
    absent=[]
    pins={}
    for i,slot in enumerate(manifest):
        k=slot['slot']
        check(source.slots[k].role=='actor_rollin_fit' and source.slots[k].parent==slot['group'],
              'Wrong training purpose')
        f=study.STORE/k
        p=folder/(k+'.pt')
        check(digest(f/'seal.json')==source.sources[k].payload,'Archive tamper')
        if backbone is not None:
            verify(f,load(f/'seal.json'))
            actual=trajectory(f,models,frame,backbone)
            if write and not p.exists():store(p,actual)
        value=torch.load(p,weights_only=True,map_location='cpu')
        if backbone is not None:
            check((value is None)==(actual is None) and (actual is None or (
              set(actual)==set(value) and all(torch.equal(value[a],v) for a,v in actual.items()))),
              'Feature parity failed')
        pins[p.name]=digest(p)
        if value is None:absent.append(k)
        else:parts.append((k,slot['group'],slot['condition'],{a:x.cuda() for a,x in value.items()}))
        if (i+1)%14==0:print('Cache',i+1,flush=True)
    out=data.collect(parts,absent)
    check(out.starts==112 and len(pins)==112,'Missing training charges')
    return out,pins
