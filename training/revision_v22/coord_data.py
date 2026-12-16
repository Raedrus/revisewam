"""Precompute causally aligned P1 features. No simulator, test archive or effect grades."""
from dataclasses import dataclass
import numpy as np
import torch
from training.revision_v2.contracts import DEST
from training.revision_v2.features import dino,robot
from training.revision_v2.replay import unpack
from training.revision_v21.executor import FLOATS
from . import coord_queries as q,opening_analysis as parent,release_data
from .contracts import load,verify,digest,check
from .release_actor import predicted_frame


@dataclass(frozen=True)
class Segment:
    key:str
    parent:str
    arm:str
    begin:int
    end:int
    cells:tuple


@dataclass(frozen=True)
class Cache:
    x:dict
    segments:tuple
    starts:int
    absent:tuple


def collect(rows,absent):
    """IDs govern sampling and slicing only. The network consumes just b, optical frame and pinv."""
    episodes=[]
    offset=0
    parts=[]
    for key,group,kind,v in rows:
        phase=v['phase'].cpu().numpy()
        n=len(phase)
        cells=tuple(np.flatnonzero(phase==k)+offset for k in np.unique(phase[phase>=0]))
        check(n and cells and all(len(x) for x in cells) and
              all(a.size(0)==n and not a.requires_grad and torch.isfinite(a).all() for a in v.values()),
              'Empty or invalid episode')
        check(v['b'].shape==(n,3,64) and v['frame'].shape==(n,6) and v['pinv'].shape==(n,7,6)
              and v['chunk'].shape==(n,8,8) and v['events'].shape==v['mask'].shape==(n,8),
              'Unexpected network channels')
        parts.append(Segment(key,group,kind,offset,offset+n,cells))
        episodes.append(v)
        offset+=n
    check(len(parts)+len(absent)==len(set([p.key for p in parts]+list(absent))),'Repeated example')
    x={name:torch.cat([e[name] for e in episodes],0) for name in episodes[0]}
    return Cache(x,tuple(parts),len(parts)+len(absent),tuple(absent))


@torch.no_grad()
def demos(models):
    records,ctx=release_data.sources()
    episodes=release_data.demonstrations(records,ctx['model'],dino())
    data=release_data.prepare(episodes)
    encoded=[]
    for net in models:
        desc=net.encode_vision(data['desc'],data['spatial'])[data['idx']]
        context=net.context(data['pixel'],data['xyz'][:,0],data['goal'])
        state,_=net.observe(data['q'],data['prev'],data['xyz'],data['velocity'],data['dq'],
                       data['age'],desc,context[:,None],data['opened'])
        encoded.append(state)
    b=torch.stack(encoded,2)
    rows=[]
    missing=[a['slot'] for a in records if not a['count']]
    for i,r in enumerate(v for v in records if v['count']):
        n=r['count']
        check(len(episodes[i]['targets'])==n,'Different demo length')
        e={k:data[k][i,:n] for k in ('j','pinv','chunk','mask','events','opened')}
        phase=torch.zeros(n,dtype=torch.long,device=b.device)
        opening=e['opened'].bool()
        phase[(~opening)&((e['chunk'][...,7]>=.0225)&e['mask']).any(1)]=1
        phase[opening]=2
        phase[opening&(data['xyz'][i,:n,2]>.075)]=3
        e.update(phase=phase,b=b[i,:n],frame=data['estimate'][i,None].expand(n,-1))
        rows.append((r['slot'],r['group'],'demo',e))
    check(len(records)==56 and len(rows)==48,'Different signed demonstration practice')
    cache=collect(rows,missing)
    valid=data['mask'][:,:,0]
    for i,net in enumerate(models):
        direct=net(data)
        cached=predict(net,cache.x,i,slice(None))
        check(all(torch.equal(x[valid],y) for x,y in zip(direct,cached,strict=True)),
              'Original demonstration feature mismatch')
    return cache,data


def predict(net,x,i,index):
    """The P1 optical head sees no scoring, intervention or label tensors."""
    return net.head(x['b'][index,i],None,x['pinv'][index],x['frame'][index])


def decision(events):
    return 2-events.flip(-1).argmax(-1)


@torch.no_grad()
def learner(models,frame):
    meta=load(q.RESULT)
    check(meta['summary']==q.summarize(meta['records']) and meta['summary']['eligible']
          and meta['authority']==digest(q.AUTH) and meta['practice']==digest(q.study.RESULT),
          'No approved learner case')
    inputs,records,book=q.source()
    check(meta['head']==book.head,'Ledger changed')
    known={r['slot']:r for r in meta['records']}
    parts=[]
    missing=[]
    errors=[]
    for row in inputs:
        k=row['slot']
        r=records[k]
        y=q.sample(row,r,book)
        check(q.identity(y)==known[k]['labels'],'Altered teaching evidence')
        if y is None:
            missing.append(k)
            continue
        folder=q.study.STORE/k
        seal=load(folder/'seal.json')
        verify(folder,{k:seal[k] for k in ('motion.npz','admission.json','learner.bin')})
        m=unpack(folder/'motion.npz')
        ids=np.flatnonzero(m['stage']==2)
        n=len(ids)
        raw=np.fromfile(folder/'learner.bin','<f4').reshape(-1,FLOATS)[:n]
        opt=load(folder/'admission.json')['measurement']['parameters'][:6]
        optical=predicted_frame(frame,opt,np.asarray(DEST,np.float32))
        xyz,J,pinv=map(np.stack,zip(*(robot(curr) for curr in m['q'][ids])))
        b=raw[:,88:280].copy().reshape(n,3,64)
        check(np.array_equal(b[:,:,52:54],np.repeat((m['q'][ids,7:]/.04)[:,None],3,1)) and
              np.array_equal(b[:,:,54:56],np.repeat((m['targets'][ids-1,7:]/.04)[:,None],3,1)),
              'Noncausal command or measurement')
        y.update(frame=np.repeat(optical[None],n,axis=0),b=b,j=J,pinv=pinv)
        x={name:torch.as_tensor(a,device='cuda') for name,a in y.items()}
        a,e,_=[torch.stack(v) for v in zip(*(predict(net,x,i,slice(None)) for i,net in enumerate(models)))]
        x.update(prior=a[:,:,0].transpose(0,1).contiguous(),old_event=e[:,:,0].transpose(0,1).contiguous())
        old=torch.as_tensor(raw.copy(),device='cuda')
        err=float((a.mean(0)[:,0]-old[:,:8]).abs().max())
        check(err<=.0001 and torch.equal(decision(e.mean(0)[:,0]),decision(old[:,64:67])) and
              torch.equal(a.mean(0)[:,0,7]>=.0225,old[:,7]>=.0225),'Frozen actor disagreement')
        errors.append(err)
        parts.append((k,r['group'],r['condition'],x))
    check(len(parts)+len(missing)==64 and set(known)==set(records),'Learner schedule drift')
    return collect(parts,missing),max(errors)


def draws(segments,parents,seed,steps,per_parent,ticks):
    """Each parent has exactly the same per-step weight, including small training folds."""
    rng=np.random.default_rng(seed)
    check(len(set(parents))==len(parents)>0 and all(r.parent in parents for r in segments),
          'Unexpected fold')
    # Build an inverse CDF per episode. The piecewise grid gives each phase equal mass.
    out=[]
    for parent_id in parents:
        episodes=[s for s in segments if s.parent==parent_id]
        check(episodes,'Unsupported training parent')
        pick=rng.integers(0,len(episodes),size=(steps,per_parent))
        example=np.empty((steps,per_parent,ticks),np.int64)
        for i,s in enumerate(episodes):
            mask=pick==i
            n=int(mask.sum())
            phase=rng.integers(0,len(s.cells),size=(n,ticks))
            ids=np.empty_like(phase)
            for j,cell in enumerate(s.cells):
                choose=phase==j
                ids[choose]=rng.choice(cell,size=int(choose.sum()))
            example[mask]=ids
        out.append(example)
    return np.concatenate(out,1).reshape(steps,-1)
