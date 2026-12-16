"""Causal PLACE imitation data. No terminal grade, camera label, outcome or setup feature."""
import numpy as np
import torch
from training.revision_v2.contracts import DEST
from training.revision_v2.control_data import align,steps,views
from training.revision_v2.features import robot,vision,wrist_points
from training.revision_v2.replay import camera,unpack
from training.revision_v2.imitate import assemble
from training.revision_v21.corrections import causal_bits
from training.revision_v21.journal import consumed
from . import signed_demo as signed,release_ledger as ledger,release_pose as pose
from .contracts import ROOT,check,verify,load,digest
from .release_actor import predicted_frame


def sources():
    """Only transfer the registered teacher identity and the learned optical context."""
    rows=signed.jobs()
    book=ledger.authorize(signed.CYCLE)
    context=load(signed.PROBE)
    check(context['authority']==digest(signed.AUTH) and context['role']=='demo_fit' and
          context['head']==book.head and context['replay']==digest(signed.RESULT),'Wrong source')
    model=context['context']
    check(model is not None and context['scores'][model['arm']]['passed']
          and model['arm']==load(signed.AUTH)['teacher'],'No qualified demonstration family')
    records=load(signed.RESULT)['records']
    schedule={row['slot']:row for row in rows}
    check(len(records)==len(schedule)==len({r['slot'] for r in records})==56,'Filtered fit')
    for r in records:
        f=signed.STORE/r['slot']
        row=schedule[f.name]
        check(r['group']==row['group'] and row['role']=='demo_fit' and consumed(f,row,digest(signed.AUTH))
              and r['seal']==book.sources[f.name].payload==digest(f/'seal.json'),'Unverified teacher')
    return records,model


def crossfit(records,model):
    # Each training row has a prediction from other parents. Subsequent roll-ins
    # always use the single full-fit frame model. No successful-only resampling.
    data=[]
    for r in records:
        if not r['count']:continue
        sample=pose.extract(signed.STORE/r['slot'])
        if sample is not None:data.append((r['group'],sample))
    x,_,y=map(np.stack,zip(*(v for g,v in data)))
    check(pose.fit(x,y)==model,'Inconsistent pose regression')
    regressors={}
    for g in sorted(set(r['group'] for r in records)):
        train=np.array([i!=g for i,_ in data])
        regressors[g]=pose.fit(x[train],y[train])
    return regressors


def sensors(folder,net,regression):
    """Training and query extraction share the exact same causal tensor construction."""
    motion=unpack(folder/'motion.npz')
    lo,hi,ids,age,hist,prev=align(motion,2)
    gate=load(folder/'admission.json')
    check(gate['decision']['admit'] is True and gate['tick']==lo,'Missing optical handoff')
    q=motion['q'][lo:hi+1]
    targets=motion['targets'][lo:hi]
    check(np.all(motion['stage'][hi:]==3) and len(targets)==hi-lo,'Unexpected suffix')
    rgb=unpack(folder/'images.npz')['crops']
    f,index=np.unique(ids,return_inverse=True)
    check(motion['frames'][f[0]]==lo and motion['frames'][f[-1]]<hi,'Invalid exposure')
    desc,spatial=vision(net,views(2,rgb[f]))
    pixel=wrist_points(camera(folder/'arrival-wrist.png'))
    xyz,j,pinv=map(np.stack,zip(*(robot(x) for x in q)))
    goal=np.asarray(DEST,np.float32)
    estimate=predicted_frame(regression,gate['measurement']['parameters'][:6],goal)
    return dict(q=q,targets=targets,age=age.astype(np.int16),hist=hist,prev=prev,desc=desc,
                spatial=spatial,index=index,pixel=pixel,xyz=xyz,j=j,pinv=pinv,goal=goal,
                opened=causal_bits(q,targets),estimate=estimate)


def demonstrations(records,model,net):
    by_group=crossfit(records,model)
    episodes=[]
    for r in records:
        if r['count']==0:continue
        f=signed.STORE/r['slot']
        info=load(f/'outcome.json')
        check(info['role']=='demo_fit' and info['source']=='demonstration_suffix','Non-teacher target')
        e=sensors(f,net,by_group[r['group']])
        check(len(e['targets'])==r['count'],'Different teacher length')
        chunk,events,mask=steps(e['q'],e['targets'])
        # A completed closed withdrawal is retained as failure. It is not a finish label.
        if not e['opened'].any():events[events==1]=2
        e.update(chunk=chunk,events=events,mask=mask)
        episodes.append(e)
    return episodes


def weights(e):
    """Normalize each demonstrated phase first and every trajectory second."""
    valid=e['mask']
    jaw=e['chunk'][...,7]
    check(np.isin(np.round(jaw[valid].astype(np.float64),5),[.002,.040]).all(),'Unknown jaw target')
    opened=e['opened'].astype(bool)
    phase=np.zeros(len(opened),np.int64)
    phase[(~opened)&((jaw>=.0225)&valid).any(1)]=1
    phase[opened]=2
    phase[opened&(e['xyz'][:-1,2]>.075)]=3
    def normalize(mask):
        w=mask*np.array([1.,.4,.25,.15,.10,.08,.06,.05],np.float32)
        for p in np.unique(phase):
            rows=phase==p
            w[rows]/=max(w[rows].sum(),1.e-12)
        return w/max(w.sum(),1.e-12)
    # Some measured failures carry an abort label but no motor target.
    events=e['events']!=-100
    check(not (events&~valid&(e['events']!=2)).any(),'Unmasked event without a command')
    return normalize(valid),normalize(events)


def prepare(episodes,device='cuda'):
    check(len(episodes)>0,'No demonstrations')
    batch=assemble(episodes,device)
    n,t=batch['q'].shape[:2]
    batch['estimate']=torch.tensor(np.stack([e['estimate'] for e in episodes]),device=device)
    fields=[(e['opened'],*weights(e)) for e in episodes]
    for i,name in enumerate(('opened','weight','event_weight')):
        x=np.zeros((n,t,*fields[0][i].shape[1:]),dtype=np.float32)
        for j,row in enumerate(fields):x[j,:len(row[i])]=row[i]
        batch[name]=torch.from_numpy(x).to(device)
    return batch
