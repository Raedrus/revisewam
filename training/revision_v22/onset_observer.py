"""Fit-only first-event identifiability study. No actuation interface."""
from collections import Counter
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import DEST
from training.revision_v2.features import robot
from training.revision_v2.replay import unpack
from . import timing_study as study,settling_practice as practice,jaw_coordination as j
from .release_actor import predicted_frame
from .contracts import ROOT,HERE,OUT,DESIGN,check,load,digest,verify,hashes,publish

PLAN=ROOT/'plans/revision-v22-release-observer.json'
STORE=OUT/'preopen-observer'
REPORT=ROOT/'reports/revision-v22-observer-20261215'
AUTH=REPORT/'authority.json'
RESULT=REPORT/'result.json'


def register():
    cfg=load(PLAN)
    check(not STORE.exists() and not RESULT.exists() and cfg['role']=='actor_rollin_fit'
          and cfg['design']==digest(DESIGN) and not any(cfg[k] for k in
          ('external','live','confirmation','promotion')) and len(set(cfg['seeds']))==3
          and cfg['arms']==['current','history'] and cfg['history']==8,'Changed purpose')
    rows,records=study.approved()
    check(not load(study.RESULT)['development'] and len(rows)==len(records)==56,'Insufficient trigger')
    paths=[PLAN,DESIGN,study.RESULT,study.AUTH,study.SUPPORT,practice.REPLAY,practice.AUTH,
           practice.ledger.locked(practice.CYCLE),practice.roll.CONTEXT,HERE/'release_actor.py',
           HERE/'onset_observer.py',HERE/'tests/test_onset_observer.py',ROOT/'training/revision_v2/features.py',
           ROOT/'training/revision_v2/sensors.py']
    publish(AUTH,dict(sources=hashes(paths),created=time.time_ns(),role=cfg['role'],
            head=load(practice.REPLAY)['head'],writable=['project','memory','head'],
            promotion=False,external=False,live=False,confirmation=False))


def measured(q,estimate):
    pose=np.stack([robot(a)[0] for a in q]).astype(np.float64)
    pos=pose[:,:3]
    err=pose-np.asarray(estimate,np.float64)
    speed=np.linalg.norm(np.diff(pos,axis=0,prepend=pos[:1]),axis=1)
    values=np.column_stack([np.linalg.norm(err[:,:2],axis=1)*1000.,np.abs(err[:,2])*1000.,
                           np.rad2deg(np.linalg.norm(err[:,3:],axis=1)),speed*10000.])
    check(np.isfinite(values).all(),'Invalid kinematics')
    return np.arcsinh(values).astype(np.float32)


def windows(values,length,current):
    n=len(values)
    ids=torch.arange(n,device=values.device)
    offset=torch.arange(1-length,1,device=values.device)
    return values[(ids[:,None]+(0 if current else 1)*offset).clamp_min(0)]


def cohort():
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    rows,mapping=study.approved()
    check(auth['head']==load(practice.REPLAY)['head'],'Source drift')
    model=load(practice.roll.CONTEXT)['context']['model']
    episodes=[]
    omitted=[]
    for row in rows:
        key=row['slot']
        rec=mapping[key]
        f=practice.STORE/key
        check(row['role']=='actor_rollin_fit' and row['group']==rec['group'] and
              digest(f/'seal.json')==rec['seal'],'Invalid fit parent')
        if not rec['place']:
            omitted.append(key)
            continue
        seal=load(f/'seal.json')
        verify(f,{k:seal[k] for k in ('motion.npz','admission.json')})
        motion=unpack(f/'motion.npz')
        entry=load(f/'admission.json')
        rows2=np.flatnonzero(motion['stage']==2)
        check(len(rows2)==rec['place'] and rows2[0]==entry['tick'] and
              np.all(np.diff(rows2)==1) and entry['decision']['admit'] is True,'Bad entry')
        on=np.flatnonzero(motion['targets'][rows2,7:].sum(1)>=.045)
        event=int(on[0]) if len(on) else None
        check(event==rec['onset'],'Unverified event')
        retained=rows2 if event is None else rows2[:event+1]
        estimate=predicted_frame(model,entry['measurement']['parameters'][:6],np.asarray(DEST,np.float32))
        features=measured(motion['q'][retained],estimate)
        episodes.append((key,row['group'],features,event))
    check(len(omitted)==9 and len(episodes)==47 and sum(r[-1] is not None for r in episodes)==44,
          'Censored cases missing')
    return episodes,omitted


def batch(episodes,length,current):
    n=max(len(s[2]) for s in episodes)
    samples=torch.zeros((len(episodes),n,length,4),device='cuda')
    y=torch.zeros((len(episodes),n),device='cuda')
    mask=torch.zeros_like(y,dtype=torch.bool)
    parents={}
    for i,(key,g,x,event) in enumerate(episodes):
        samples[i,:len(x)]=windows(torch.as_tensor(x,device='cuda'),length,current)
        mask[i,:len(x)]=True
        if event is not None:
            check(event==len(x)-1,'Exposure after first opening')
            y[i,event]=1.
        parents.setdefault(g,[]).append(i)
    return samples,y,mask,{g:torch.tensor(v,device='cuda') for g,v in sorted(parents.items())}


class Observer(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(4,32),nn.SiLU())
        self.memory=nn.GRU(32,40,batch_first=True)
        self.head=nn.Linear(40,1)

    def forward(self,x):
        _,h=self.memory(self.project(x.flatten(0,1)))
        return self.head(h[0]).reshape(x.shape[:2])


def nll(logits,target,mask):
    return (F.binary_cross_entropy_with_logits(logits,target,reduction='none')*mask).sum(1).mean()


def train(net,arrays,held,seed,cfg):
    x,y,mask,buckets=arrays
    train_ids=[v for k,v in buckets.items() if k!=held]
    check(len(train_ids)==3 and all(not torch.isin(v,buckets[held]).any() for v in train_ids),
          'Invalid fold')
    params=list(net.parameters())
    check(sorted({k.split('.')[0] for k,_ in net.named_parameters()})==sorted(load(AUTH)['writable']),
          'Outside optimizer scope')
    opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['decay'],fused=True)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['floor'])
    rng=torch.Generator(device=x.device).manual_seed(seed)
    for _ in range(cfg['steps']):
        i=torch.cat([pool[torch.randint(len(pool),(cfg['batch_per_parent'],),generator=rng,device=x.device)]
                     for pool in train_ids])
        opt.zero_grad(set_to_none=True)
        loss=nll(net(x[i]),y[i],mask[i])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()


def outcome(scores,event):
    p=np.asarray(scores,np.float64)
    check(p.ndim==1 and len(p)>0 and np.all((p>=0)&(p<=1)) and
          (event is None or event==len(p)-1),'Invalid hazard')
    hit=np.flatnonzero(p>=.5)
    first=int(hit[0]) if len(hit) else None
    label=('quiet' if first is None else 'spurious') if event is None else (
           'missed' if first is None else 'early' if first<event else 'exact')
    p=np.clip(p,1.e-12,1.-1.e-12)
    loss=-np.log1p(-p[:event]).sum()
    if event is not None:loss-=np.log(p[event])
    return dict(first=first,kind=label,nll=float(loss),peak=float(p.max()),last=float(p[-1]))


def summarize(rows):
    check(len({r['key'] for r in rows})==len(rows)==47 and len({r['group'] for r in rows})==4,
          'Coverage')
    def stats(part,arm):
        counts=Counter(r[arm]['kind'] for r in part)
        return dict(n=len(part),nll=float(np.mean([r[arm]['nll'] for r in part])),
                    **{k:counts[k] for k in ('exact','early','missed','spurious','quiet')})
    arms={}
    for name in ('current','history'):
        arms[name]=dict(stats(rows,name),parents={g:stats([r for r in rows if r['group']==g],name)
                                    for g in sorted({r['group'] for r in rows})})
    current,hist=arms.values()
    groups=sum(hist['parents'][g]['exact']>r['exact'] for g,r in current['parents'].items())
    advance=(hist['exact']>=12 and hist['early']<19 and hist['spurious']<=1 and
             hist['exact']>=current['exact']+5 and groups>=3 and hist['nll']<current['nll'])
    return dict(arms=arms,improved_parents=groups,representation_study=advance)


def evaluate(write=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    episodes,omitted=cohort()
    cfg=load(PLAN)
    rows=[dict(key=k,group=g,onset=t,n=len(x),inputs=digest(x.tobytes())) for k,g,x,t in episodes]
    files={}
    for arm in cfg['arms']:
        arrays=batch(episodes,cfg['history'],arm=='current')
        for fold,(held,ids) in enumerate(arrays[-1].items()):
            preds=[]
            for seed in cfg['seeds']:
                torch.manual_seed(seed)
                model=Observer().cuda()
                path=STORE/arm/f'{fold}-{seed}.pt'
                if write and not path.exists():
                    train(model,arrays,held,seed,cfg)
                    publish(path,j.save_tensor({k:v.cpu() for k,v in model.state_dict().items()}))
                model.load_state_dict(torch.load(path,map_location='cuda',weights_only=True))
                files[str(path.relative_to(STORE))]=digest(path)
                with torch.inference_mode():preds.append(model.eval()(arrays[0][ids]).sigmoid().cpu())
            ensemble=torch.stack(preds).mean(0)
            for jx,i in enumerate(ids.tolist()):
                r=rows[i]
                check(held==r['group'] and arm not in r,'Parent leakage')
                r[arm]=outcome(ensemble[jx,:r['n']].numpy(),r['onset'])
            print(arm,fold,Counter(rows[i][arm]['kind'] for i in ids.tolist()),flush=True)
    return dict(authority=digest(AUTH),records=rows,omitted=omitted,checkpoints=files,summary=summarize(rows),
                actor_update=False,live=False,external=False,confirmation=False,promotion=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='fit':
        check(not RESULT.exists(),'Completed')
        data=evaluate(True)
        publish(RESULT,data)
        print(data['summary'])
    elif sys.argv[1]=='verify':check(evaluate()==load(RESULT),'Drift')
    else:raise ValueError('Unknown command')


if __name__=='__main__':main()
