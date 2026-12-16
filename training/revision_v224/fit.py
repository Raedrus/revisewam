"""Freeze a two-scale forecaster on prior fit-only upstream experience."""
from collections import Counter,defaultdict
from pathlib import Path
import io
import time
import sys
import torch
import numpy as np
from training.revision_v2 import policy
from training.revision_v2.replay import unpack
from training.revision_v2.state_consistency import pose
from training.world_model.models_v2 import PandaFK
from training.revision_v21 import bridge
from training.revision_v21.relabel import fingerprint
from training.revision_v222 import sources as old,assess as prior
from training.revision_v223 import fit as previous
from training.revision_v223.visual import Refresh,Visual
from .common import *
from . import model as m,targets


def enroll():
    c=cfg()
    f=previous.enrollment()
    check(len(f)==84 and {r['draw'] for r in f}==set(c['draws']) and
          all(r['lineage']['role']=='A_fit' for r in f) and
          digest(old.roles.ACTOR/'bundle.json')==c['actor'],'Source permission')
    return f


def register():
    check(not any(x.exists() for x in (AUTH,WEIGHTS,LOCK,MOTION,STORE)),'Study already started')
    f=enroll()
    files=[PLAN,DESIGN,ROOT/'REVISEWAM_2_2_2_PROTOCOL.md',old.LOCK,previous.LOCK,previous.FITA,
          ROOT/'training/revision_v222/assess.py',ROOT/'training/revision_v21/bridge.py',
          ROOT/'training/revision_v223/packets.py',ROOT/'training/revision_v223/ledger.py',
          *(ROOT/k for k in load(previous.FITA)['hashes']),
          *(HERE/n for n in ('common.py','model.py','fit.py','targets.py','worker.py','tests/test_model.py'))]
    publish(AUTH,dict(sources=hashes(files),rows=f,time=time.time_ns(),external=False,task_fit=False))


def response(j,seed,actor):
    base=prior.networks(j,actor,old.cfg(),old.frozen())[f'corrected-{seed}']
    key=f'{j}-{seed}-plain'
    entry=previous.locked()['models'][key]
    net=Visual(j,'plain')
    net.load_state_dict(torch.load(previous.WEIGHTS/(key+'.pt'),weights_only=True,map_location='cpu'))
    check(fingerprint(base)==entry['prior'] and fingerprint(net)==entry['weights'] and
          fingerprint(actor)==entry['actor'],'Incompatible visual and motion interfaces')
    return Refresh(base,net.eval().requires_grad_(False)).eval().requires_grad_(False)


def teacher_inputs(a,s,fk):
    data=s.data
    q=data['history'][:,-1]
    xyz=pose(fk,q)
    delta=torch.cat([xyz[:1]*0,xyz.diff(dim=0)])
    b=data['actor']
    ctx=b[:,56:62]*a.pose_scale+a.pose_mean
    sensory=torch.cat([q/a.arm_scale,(data['previous']-q)/.05,
          (q-data['history'][:,-2])/.01,(xyz-a.pose_mean)/a.pose_scale,delta/a.vel_scale,
          (xyz-ctx)/a.pose_scale,data['age'][:,None].float()/3,data['visual']*.15],1)
    tokens=a.obs(sensory)
    check(tokens.shape==(len(s),56),'Missing actor inputs')
    return tokens


def observations(actor,parts,fk):
    init=old.data.windows(actor,[(s,0) for s in parts],1).initial
    when=[]
    end=[]
    response=[]
    jumps=[]
    for idx,s in enumerate(parts):
        folder=old.roles.OLD/'slots'/s.record.slot
        check(s.record.role=='A_fit' and s.draw in old.FIT and digest(folder/'seal.json')==s.record.source,
              'No held or unrelated data')
        seal=load(folder/'seal.json')
        verify(folder,{k:seal[k] for k in ('motion.npz','outcome.json')})
        record=unpack(folder/'motion.npz')
        local=record['q'][np.r_[np.flatnonzero(record['stage']==actor.skill),
                      np.flatnonzero(record['stage']==actor.skill)[-1]+1]]
        q=torch.from_numpy(local)
        check(torch.equal(q[1:],s.data['post']),'Different motion')
        when.append(m.timing(q,fk,actor.skill))
        response.append(targets.targets(folder,record['q'],actor.skill,len(s)))
        end.append(torch.cat((s.data['actor'][-1],s.data['post'][-1])))
        tokens=teacher_inputs(actor,s,fk)
        t=torch.tensor(when[-1])[None]
        p=torch.nn.functional.one_hot(t,TICKS[actor.skill]+1).float()
        windows=m.event_windows(p,len(s))[1][0]
        start=0
        for region,lo,hi in windows:
            if lo>start:
                jumps.append((idx,region,start,lo-start,m.jump_target(tokens,s,lo,start)))
            start=hi
    return init,torch.tensor(when),torch.stack(end),torch.stack(response),jumps


from training.revision_v2.contracts import TICKS


def fit_bridge(s,idx,when,end,jumps,weights,seed):
    x=m.context(s)
    selected=set(idx.tolist())
    examples=[(i,j,a,n,t) for i,j,a,n,t in jumps if i in selected]
    key=torch.cat([m.jump_key(x[i:i+1],j,a,n,s.skill) for i,j,a,n,t in examples])
    target=torch.stack([t for i,j,a,n,t in examples])
    masses=torch.stack([weights[i] for i,j,a,n,t in examples])
    return dict(timing=m.fit_times(x[idx],when[idx],weights[idx],s.skill),
                gap=m.ridge(key,target,masses,seed+3),
                state=m.ridge(x[idx],end[idx],weights[idx],seed+5))


def lookup(s,y):
    if s.skill:return y.nanmean(0)[None]
    values=s.goal[:,-2:]
    output=[]
    for a in PANEL:
        mask=(values==values.new_tensor(a.normalized())).all(1)
        target=y[mask].nanmean(0)
        # Missing within-command outcomes use the same unconditional fit-only mean.
        output.append(torch.where(target.isfinite(),target,y.nanmean(0)))
    return torch.stack(output)


@torch.no_grad()
def train(actor,parts,fk,observed,fast,seed):
    s,when,end,outcomes,jumps=observed
    n=len(parts)
    groups=torch.tensor([x.draw for x in parts])
    check(set(groups.tolist())==set(old.FIT),'Missing fit groups')
    mass=torch.tensor([1./int((groups==x).sum()) for x in groups])
    feats={}
    # Leave whole parents out of intermediate bridge and state predictions.
    # Inherited frozen short predictors used these fit groups in the prior study.
    for group in old.FIT:
        tr=torch.where(groups!=group)[0]
        va=torch.where(groups==group)[0]
        bridge_model=fit_bridge(s,tr,when,end,jumps,mass,seed)
        values=m.features(m.subset(s,va),actor,fk,fast,bridge_model)[0]
        for k,a in values.items():
            if k not in feats:feats[k]=a.new_zeros(n,a.size(1))
            feats[k][va]=a
    final=fit_bridge(s,torch.arange(n),when,end,jumps,mass,seed)
    final['heads']={k:m.ridge(v,outcomes,mass,seed+7) for k,v in feats.items() if k!='command'}
    final['lookup']=lookup(s,outcomes)
    check(torch.isfinite(final['lookup']).all(),'Unidentified sensor targets')
    return final


def run():
    torch.set_num_threads(1)
    verify(ROOT,load(AUTH)['sources'])
    check(not any(p.exists() for p in (LOCK,STORE,MOTION)),'Study sealed')
    parts=enroll()
    check(parts==load(AUTH)['rows'],'Fit drift')
    fk=PandaFK()
    table={}
    for j,actor in enumerate(policy.models(old.roles.ACTOR,device='cpu')[:2]):
        segments=previous.selected(actor,parts)
        observed=observations(actor,segments,fk)
        before=fingerprint(actor)
        for seed in SEEDS:
            name=f'{j}-{seed}'
            file=WEIGHTS/(name+'.pt')
            fast=response(j,seed,actor)
            b=fingerprint(fast)
            fitted=train(actor,segments,fk,observed,fast,seed)
            check(before==fingerprint(actor) and b==fingerprint(fast),'Frozen component changed')
            payload=dict(forecast=fitted,fast=fast.state_dict(),actor=actor.state_dict(),skill=j,seed=seed)
            buf=io.BytesIO()
            torch.save(payload,buf)
            if not file.exists():publish(file,buf.getvalue())
            check(digest(file)==digest(buf.getvalue()),'Resume drift')
            table[name]=dict(sha=digest(file),actor=before,fast=b,episodes=len(segments),
                      transitions=sum(len(s) for s in segments),windows=len(observed[-1]),
                      observed=observed[3].isfinite().sum(0).tolist(),timing=(observed[1]>0).sum(0).tolist())
            print('FROZEN',name,flush=True)
    publish(LOCK,dict(weights=table,fit=digest(AUTH),time=time.time_ns(),promotion=False,external=False))


if __name__=='__main__':{'register':register,'run':run}[sys.argv[1]]()
