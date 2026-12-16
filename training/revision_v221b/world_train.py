"""Factual response training and censored free-decoding tests on frozen upstream actors."""
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import io
import sys
import time
import numpy as np
import torch
from training.revision_v2.policy import models
from training.revision_v21 import effects,rollout
from training.revision_v21.pools import Lineage,allow_fit
from training.revision_v21.relabel import fingerprint
from training.world_model.models_v2 import PandaFK
from training.revision_v22.contracts import load,check,digest,serial,publish
from . import world_data as d

ARMS=('command','masked')


@dataclass(frozen=True)
class Segment:
    record:Lineage
    draw:int
    skill:int
    data:dict

    def __post_init__(self):
        a=self.data
        n=len(a['age'])
        check(self.record.role=='A_fit' and self.skill in (0,1) and n>=9 and
              set(a)=={'actor','history','previous','age','phase','visual','goal','severe','issued','post','event','outcome'}
              and a['actor'].shape==(n,64) and a['history'].shape==(n,5,9) and a['visual'].shape==(n,24)
              and torch.equal(a['history'][1:,-1],a['post'][:-1]) and
              torch.equal(a['previous'][1:],a['issued'][:-1]) and not a['event'][:-1].any()
              and (a['outcome'][:-1]==0).all(),'Invalid segment')

    def __len__(self):return len(self.data['age'])


def segments(rows,draws,skill):
    index=load(d.PACKETS)
    check(index['archive']==digest(d.AUTH) and set(index['rows'])=={r['lineage']['slot'] for r in rows},
          'Detached response data')
    out=[]
    for row in rows:
        if row['draw'] not in draws:continue
        record=Lineage(**row['lineage'])
        slot=record.slot
        packet=index['rows'][slot]
        if not packet['lengths'][skill]:continue
        path=d.CACHE/(slot+'.npz')
        check(digest(path)==packet['sha'],'Response cache changed')
        with np.load(path,allow_pickle=False) as f:
            check(str(f['provenance'])==digest(serial([row,digest(d.AUTH)])),'Sample substitution')
            data={k[1:]:torch.from_numpy(f[k]) for k in f.files if k.startswith(str(skill))}
        out.append(Segment(record,row['draw'],skill,data))
    allow_fit([s.record for s in out],'A_fit')
    check(set(draws)=={s.draw for s in out},'No skill observations for a parent')
    return out


def windows(actor,selections,h):
    """Targets after the initial tick are stored separately from the causal state."""
    n=len(selections)
    check(h in effects.HORIZONS and n and all(i>=0 and i+h<=len(s) and actor.skill==s.skill
          for s,i in selections),'Window crosses skill or episode')
    def initial(k):return torch.stack([s.data[k][i] for s,i in selections])
    def sequence(k):return torch.stack([s.data[k][i:i+h] for s,i in selections])
    def next_steps(k):
        return torch.stack([s.data[k][torch.arange(i+1,i+h+1).clamp_max(len(s)-1)] for s,i in selections])
    b=initial('actor')
    ctx=torch.cat([b[:,56:62]*actor.pose_scale+actor.pose_mean,
                   b[:,62:64]*actor.pose_scale[:2]+actor.pose_mean[:2]],1)
    state=rollout.State21(actor.skill,b[:,None],initial('history'),initial('previous'),
           initial('age').long(),initial('phase').long(),initial('visual'),ctx,initial('goal'),
           torch.zeros(n,4,dtype=torch.bool),initial('severe'),torch.ones(n,dtype=torch.bool),
           torch.zeros(n,dtype=torch.bool),torch.zeros(n,64))
    observed=torch.stack([torch.arange(i+1,i+h+1)<len(s) for s,i in selections])
    event=sequence('event')
    refresh=((sequence('phase')+1)%3==0)|(event==1)
    check(torch.equal((next_steps('age')==0)[observed],refresh[observed]),'Exposure mismatch')
    return effects.ResponseWindow(state,sequence('issued'),sequence('post'),next_steps('visual'),
        refresh,sequence('outcome'),event,next_steps('actor')[:,:,None,:40],observed,torch.full_like(event,-1))


def train(actor,parts,cfg,blind):
    check({s.draw for s in parts}==set(cfg['train_draws']) and
          not any(s.draw in cfg['diagnostic_draws'] for s in parts),'Held parent in optimizer')
    groups=defaultdict(list)
    for seg in parts:groups[seg.record.parent].append(seg)
    seed=cfg['seed']+actor.skill
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    dyn=rollout.ActionDynamics21(actor.skill,blind)
    fk=PandaFK()
    opt=torch.optim.AdamW(dyn.parameters(),lr=cfg['lr'])
    log=[]
    for k in range(cfg['updates']):
        h=(1,2,3)[k%3]
        choices=[]
        for group in sorted(groups):
            pool=groups[group]
            for _ in range(cfg['per_parent']):
                s=pool[int(rng.integers(len(pool)))]
                i=int(rng.integers(len(s)-h+1))
                choices.append((s,i))
        w=windows(actor,choices,h)
        losses,summary=effects.update([actor],fk,dyn,opt,w,[s.record for s,_ in choices],k%2==0)
        if k<6 or k>=cfg['updates']-6:log.append(dict(update=k+1,loss=losses,prefix=summary['prefix']))
    return dyn.eval().requires_grad_(False),log


def run():
    rows=d.verify_enrollment()
    cfg=load(d.PLAN)
    check(digest(d.AUTH)==load(d.PACKETS)['archive'] and not d.TRAIN.exists(),'Scope mismatch')
    actors=models(d.roles.ACTOR,device='cpu')[:2]
    results={}
    for j,actor in enumerate(actors):
        before=fingerprint(actor)
        parts=segments(rows,cfg['train_draws'],j)
        for name in ARMS:
            net,losses=train(actor,parts,cfg,name=='masked')
            check(before==fingerprint(actor),'Mutated actor')
            id=f'{j}-{name}'
            f=d.WEIGHTS/(id+'.pt')
            buffer=io.BytesIO()
            torch.save(net.state_dict(),buffer)
            publish(f,buffer.getvalue())
            results[id]=dict(sha=digest(f),actor=before,model=fingerprint(net),losses=losses,
                 episodes=len(parts),parents=len({x.record.parent for x in parts}),ticks=sum(map(len,parts)))
            print('FROZEN',id,len(parts),flush=True)
    publish(d.TRAIN,dict(models=results,authority=digest(d.AUTH),packets=digest(d.PACKETS),
               held_out=cfg['diagnostic_draws'],finished=time.time_ns(),external=False,live=False))


@torch.no_grad()
def measure(actor,net,part):
    fk=PandaFK()
    axis=effects.HORIZONS
    cumulative=np.zeros(9,dtype=np.int64)
    action_prefix=np.zeros(9,dtype=np.int64)
    n=len(part)-8
    total=0
    absolute=torch.zeros(9,dtype=torch.float64)
    for start in range(0,n,256):
        w=windows(actor,[(part,i) for i in range(start,min(n,start+256))],9)
        s=w.initial
        delta,_,_=net(s,w.issued[:,0])
        absolute+=(s.q+delta-w.q[:,0]).abs().double().sum(0)
        total+=len(s.q)
        trace=effects.unroll([actor],fk,net,w,False)
        rows=[item for new,item in trace]
        cmd=torch.stack([q['applied'] for q in rows],1)
        issued=torch.stack([q['issued'] for q in rows],1)
        refresh=torch.stack([q['refresh'] for q in rows],1)
        event=2-torch.stack([q['events'] for q in rows],1).flip(-1).argmax(-1)
        outside=torch.stack([q['excursion'] for q in rows],1)
        match=rollout.factual_prefix(cmd,w.issued,issued)
        # A legal decision is tested before its successor is available.
        prior=torch.cat([torch.ones_like(match[:,:1]),(~outside[:,:-1]).long().cumprod(1).bool()],1)
        paired=(match&prior&(event==w.event)&(refresh==w.refresh)).long().cumprod(1).bool()
        cumulative+=paired.sum(0).numpy()
        action_prefix+=match.sum(0).numpy()
    check(total==n and np.all(np.diff(cumulative)<=0) and np.all(cumulative<=action_prefix),'Lost window')
    mae=absolute/n
    return dict(draw=part.draw,slot=part.record.slot,windows=n,
          survived=[int(cumulative[k-1]) for k in axis],commands=[int(action_prefix[k-1]) for k in axis],
          arm_mrad=float(mae[:7].mean()*1000),finger_mm=float(mae[7:].mean()*1000))


def summarize(records):
    n=sum(x['windows'] for x in records)
    return dict(episodes=len(records),windows=n,
          prefix_rate=(np.sum([r['survived'] for r in records],0)/n).tolist(),
          **{k:sum(r[k]*r['windows'] for r in records)/n for k in ('arm_mrad','finger_mm')})


def assess():
    rows=d.verify_enrollment()
    cfg=load(d.PLAN)
    freeze=load(d.TRAIN)
    check(freeze['packets']==digest(d.PACKETS) and freeze['authority']==digest(d.AUTH)
          and freeze['held_out']==cfg['diagnostic_draws'],'Unsealed dynamics')
    actors=models(d.roles.ACTOR,device='cpu')[:2]
    output={}
    for j,actor in enumerate(actors):
        parts=segments(rows,cfg['diagnostic_draws'],j)
        for name in ARMS:
            key=f'{j}-{name}'
            path=d.WEIGHTS/(key+'.pt')
            m=freeze['models'][key]
            check(digest(path)==m['sha'] and m['actor']==fingerprint(actor),'Changed weights')
            net=rollout.ActionDynamics21(j,name=='masked')
            net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
            net.eval().requires_grad_(False)
            check(fingerprint(net)==m['model'],'Model identity mismatch')
            records=[measure(actor,net,p) for p in parts]
            output[key]=dict(records=records,overall=summarize(records),parents={
                str(n):summarize([r for r in records if r['draw']==n]) for n in freeze['held_out']})
    return dict(lock=digest(d.TRAIN),result=output,horizons=list(effects.HORIZONS),assigned=28,
                live=False,selection=False,confirmation=False,external=False)


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1:]==['fit']:run()
    elif sys.argv[1:]==['assess']:publish(d.RESULT,assess())
    elif sys.argv[1:]==['verify']:check(serial(assess())==serial(load(d.RESULT)),'Different forecast audit')
    else:raise ValueError('Invalid operation')
