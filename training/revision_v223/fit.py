"""Fit only the new feature predictors on the declared 84 historical trajectories."""
from collections import defaultdict
from dataclasses import fields
from pathlib import Path
import sys
import io
import time
import numpy as np
import torch
import torch.nn.functional as F
from training.revision_v2.policy import models
from training.revision_v2.actuator import imagine
from training.revision_v2.state_consistency import pose
from training.revision_v21 import rollout
from training.revision_v21.relabel import fingerprint
from training.revision_v222 import sources as old,assess as reference
from training.world_model.models_v2 import PandaFK
from .collect import PLAN,HERE,AUTH,STORE,BASE,REPORT,check,digest,serial,load,verify,publish,hashes,ROOT,roles
from .visual import Visual,ARMS,inputs

CONFIG=ROOT/'plans/revision-v223-visual-fit.json'
FITA=REPORT/'fit-authority.json'
LOCK=REPORT/'frozen-vision.json'
INDEX=REPORT/'validation-packets.json'
RESULT=REPORT/'comparison.json'
WEIGHTS=BASE/'weights'
CACHE=BASE/'packets'


def settings():
    c=load(CONFIG)
    experiment=load(PLAN)
    check(c['variants']==list(ARMS) and c['seeds']==experiment['seeds']==[22201,22202,22203] and
          experiment['role']=='A_valid' and experiment['actor']==digest(roles.ACTOR/'bundle.json')
          and c['fit']==list(old.FIT) and c['updates']>0 and c['sequences']%6==0
          and c['fits']==2*len(ARMS)*len(c['seeds']) and not c['promotion'],'Unregistered fit')
    return c


def register():
    check(not any(p.exists() for p in (FITA,LOCK,WEIGHTS,CACHE,INDEX,RESULT)),'Budget spent')
    cfg=settings()
    raw=load(old.AUTH)
    check(raw['fit_role']=='A_fit' and len(raw['fit'])==84 and {r['draw'] for r in raw['fit']}==set(cfg['fit']),
          'Training permissions')
    check(load(old.LOCK)['authority']==digest(old.AUTH),'Different motion model')
    bundle=[CONFIG,PLAN,AUTH,old.LOCK,old.AUTH,old.old.PACKETS,old.old.AUTH,old.old.TRAIN,
            *(ROOT/path for path in raw['sources']),
            *(HERE/p for p in ('__init__.py','visual.py','fit.py','evaluate.py','packets.py','tests/test_visual.py'))]
    verify(ROOT,raw['sources'])
    publish(FITA,dict(hashes=hashes(bundle),fit=digest(serial(raw['fit'])),created=time.time_ns(),
            motion=digest(AUTH),external=False,placement=False,selection=False))


def enrollment():
    a=load(FITA)
    verify(ROOT,a['hashes'])
    expected=load(old.AUTH)['fit']
    check(a['fit']==digest(serial(expected)) and a['motion']==digest(AUTH) and
          all(x['lineage']['role']=='A_fit' and x['draw'] in old.FIT for x in expected) and
          not any(a[k] for k in ('placement','external','selection')),'Wrong training history')
    return expected


def locked():
    b=load(LOCK)
    check(b['authority']==digest(FITA) and len(b['models'])==settings()['fits']
          and b['time']>load(FITA)['created'] and not b['promotion'],'Missing model')
    for k,r in b['models'].items():
        check(digest(WEIGHTS/(k+'.pt'))==r['sha'],'Model drift')
    return b


def selected(actor,records):
    j=actor.skill
    eligible={x['lineage']['slot']:(x['lineage'],x['draw']) for x in records}
    # Load only the fit records using the old packet index, without any diagnostic or live packet.
    parts=old.data.segments(load(old.old.AUTH)['rows'],old.FIT,j)
    check(len(parts)==[84,80][j] and all(eligible.get(s.record.slot)==(old.asdict(s.record),s.draw)
             and s.record.role=='A_fit' and s.draw in old.FIT for s in parts),'Ineligible trajectory')
    return parts


@torch.no_grad()
def examples(actor,parts,prior):
    """Examples end just before a scheduled exposure, within a single invocation."""
    check(not prior.training and not actor.training and all(s.draw in old.FIT and
          s.record.role=='A_fit' and s.skill==actor.skill for s in parts),'No assessment fitting')
    ticks=[]
    groups=defaultdict(list)
    for part in parts:
        ids=[i for i in range(len(part)-1) if part.data['age'][i+1]==0]
        if len(ids)<4:continue
        start=len(ticks)
        ticks.extend((part,i) for i in ids)
        groups[part.draw].append((start,start+len(ids)-3))
    check(set(groups)==set(old.FIT),'Missing fit parent')
    fk=PandaFK()
    pieces=defaultdict(list)
    for i in range(0,len(ticks),512):
        batch=ticks[i:i+512]
        w=old.data.windows(actor,batch,2)
        check(w.refresh[:,0].all() and w.observed[:,0].all() and not w.event[:,0].any(),'Crossed boundary')
        s=w.initial
        u=w.issued[:,0]
        delta=prior(s,u)[0]
        q=s.q+delta
        lo=q.new_tensor([*rollout.Q_MIN,0,0])
        hi=q.new_tensor([*rollout.Q_MAX,.04,.04])
        q=q.clamp(lo,hi)
        xyz=pose(fk,q)
        item=dict(x=inputs(s,u,delta),blind=inputs(s,u,delta,True),v=s.visual,
                  q=q,u=u,xyz=xyz,velocity=xyz-pose(fk,s.q),dq=q-s.q,
                  ctx=s.context,h=s.actor[:,0,:40],goal=s.goal,inv=fk(q)[1],
                  target=w.view[:,0],goal_command=w.issued[:,1])
        for name,value in item.items():pieces[name].append(value.detach())
    return {name:torch.cat(values) for name,values in pieces.items()},groups


def action(actor,d,v):
    n=len(v)
    q=d['q']
    args=[q,d['u'],d['xyz'],d['velocity'],d['dq'],q.new_zeros(n),v,d['ctx']]
    z,_=actor.observe(*(a[:,None] for a in args),hidden=d['h'][None].contiguous())
    packet=actor.decode(z[:,0],d['goal'],d['inv'])[0][:,0]
    return imagine(q,packet)


def batches(cfg,seed,groups):
    rng=np.random.default_rng(seed)
    rows=[]
    for _ in range(cfg['updates']):
        starts=[]
        for group in sorted(groups):
            pool=groups[group]
            for _ in range(cfg['sequences']//len(groups)):
                a,b=pool[int(rng.integers(len(pool)))]
                starts.append(int(rng.integers(a,b)))
        rows.append(np.asarray(starts)[:,None]+np.arange(4))
    return torch.from_numpy(np.stack(rows)).long()


def train(actor,mode,seed,pack,epochs,cfg):
    check(mode in ARMS and not any(p.requires_grad for p in actor.parameters()),'Frozen actor required')
    torch.manual_seed(seed)
    net=Visual(actor.skill,mode)
    initial=fingerprint(net)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    trace=[]
    scale=torch.tensor([.0001]*7+[.00002]*2)
    for i,b in enumerate(epochs):
        ids=b.flatten()
        row={k:t[ids] for k,t in pack.items()}
        change,h,z=net.prediction(row['blind' if mode=='blind' else 'x'],row['v'])
        predicted=change+row['v']
        feature=F.smooth_l1_loss(predicted,row['target'],beta=.025)
        control=action(actor,row,predicted)
        error=(control-row['goal_command'])/scale
        motor=torch.log1p(error.square()).mean()
        penalty=net.penalty(h,z)
        loss=feature+cfg['motor_weight']*motor+penalty
        check(torch.isfinite(loss),'Nonfinite visual fit')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i in (0,len(epochs)-1):
            trace.append(dict(update=i+1,feature=float(feature.detach()),motor=float(motor.detach()),
                              regularization=float(penalty.detach())))
    return net.eval().requires_grad_(False),dict(trace=trace,initial=initial)


def run():
    torch.set_num_threads(1)
    check(not any(p.exists() for p in (INDEX,LOCK,CACHE,RESULT)),'Fit closed')
    cfg=settings()
    cohort=enrollment()
    results={}
    for j,actor in enumerate(models(roles.ACTOR,device='cpu')[:2]):
        parts=selected(actor,cohort)
        priors=reference.networks(j,actor,old.cfg(),old.frozen())
        before=fingerprint(actor)
        for seed in cfg['seeds']:
            prior=priors[f'corrected-{seed}']
            identity=fingerprint(prior)
            pack,groups=examples(actor,parts,prior)
            seed_actual=seed+1000*j
            epochs=batches(cfg,seed_actual,groups)
            keys=[]
            for mode in ARMS:
                key=f'{j}-{seed}-{mode}'
                keys.append(key)
                path=WEIGHTS/(key+'.pt')
                note=path.with_suffix('.json')
                if not note.exists():
                    model,stats=train(actor,mode,seed_actual,pack,epochs,cfg)
                    buf=io.BytesIO()
                    torch.save(model.state_dict(),buf)
                    if not path.exists():publish(path,buf.getvalue())
                    check(digest(path)==digest(buf.getvalue()),'Mismatched unfinished weight')
                    publish(note,dict(**stats,authority=digest(FITA),key=key,seed=seed,skill=j,variant=mode,
                        actor=before,prior=identity,weights=fingerprint(model),sha=digest(path),
                        examples=len(pack['v']),episodes=len(parts),batches=digest(epochs.numpy().tobytes())))
                result=load(note)
                check(result['authority']==digest(FITA) and result['key']==key and result['sha']==digest(path)
                      and result['actor']==before==fingerprint(actor) and result['prior']==identity==fingerprint(prior)
                      and result['batches']==digest(epochs.numpy().tobytes()),'Fit drift')
                results[key]=result
                print('SEALED',key,flush=True)
            check(len({results[k]['initial'] for k in keys})==1,'Different initialization')
    check(len(results)==cfg['fits'],'Incomplete comparison')
    publish(LOCK,dict(authority=digest(FITA),models=results,time=time.time_ns(),promotion=False))


if __name__=='__main__':{'register':register,'run':run}[sys.argv[1]]()
