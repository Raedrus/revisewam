"""P1 recorded-prefix decoder fit. No live launch, rollouts or seating labels."""
import sys
import time
from collections import Counter
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_v2.replay import unpack
from training.revision_v2.contracts import DEST
from training.revision_v21.executor import FLOATS
from . import temporal_margin as obs,learner_coverage as coverage,jaw_coordination as j
from .motion_readout import components,decode,JawFeature
from .release_actor import predicted_frame
from .contracts import ROOT,HERE,DESIGN,OUT,check,verify,load,digest,publish,hashes

PLAN=ROOT/'plans/revision-v22-temporal-jaw.json'
AUTH=obs.REPORT/'jaw-authority.json'
RESULT=obs.REPORT/'jaw-result.json'
STORE=OUT/'temporal-jaw'


def register():
    cfg=load(PLAN)
    evidence=load(obs.RESULT)
    check(cfg['design']==digest(DESIGN) and cfg['models']==['no_motion','no_previous','combined']
          and cfg['members']==load(j.PLAN)['members'] and cfg['seeds']==load(obs.PLAN)['seeds'] and
          not any(cfg[k] for k in ('live','external','promotion','confirmation')) and not STORE.exists()
          and not RESULT.exists() and evidence['summary']==obs.summary(evidence['records']) and
          evidence['authority']==digest(obs.AUTH) and evidence['summary']['offline_study'],'Observer ineligible')
    verify(obs.STORE,evidence['checkpoints'])
    _,_,book=obs.sources()
    files=[PLAN,DESIGN,obs.AUTH,obs.RESULT,obs.PLAN,obs.reference.RESULT,coverage.AUTH,coverage.RESULT,
           HERE/'motion_readout.py',HERE/'temporal_jaw.py',HERE/'temporal_margin.py',
           HERE/'tests/test_temporal_jaw.py',HERE/'release_actor.py',HERE/'opening_analysis.py',
           HERE/'jaw_coordination.py',HERE/'release_worker.py']
    publish(AUTH,dict(sources=hashes(files),head=book.head,created=time.time_ns(),writable=['coefficients'],
                 n=15,parent=coverage.s.old.components()[1],external=False,promotion=False,confirmation=False,live=False))


def weights(onset,n):
    indexes=torch.arange(n)
    if onset is None:return torch.ones(n)/n
    check(0<=onset<n,'After trajectory')
    phase=torch.zeros(n,dtype=torch.long)
    phase[indexes>=onset-8]=1
    phase[indexes==onset]=2
    phase[indexes>onset]=3
    mass=1./torch.bincount(phase)[phase]
    return mass/mass.sum()


@torch.no_grad()
def archive():
    verify(ROOT,load(AUTH)['sources'])
    verify(ROOT,load(obs.AUTH)['sources'])
    verify(obs.STORE,load(obs.RESULT)['checkpoints'])
    rows,seen,book=obs.sources()
    check(book.head==load(AUTH)['head'] and coverage.s.old.components()[1]==load(AUTH)['parent'],
          'Different cohort or actor')
    models,arm_frame=j.diagnosis.load_models()
    motion_frame=load(obs.reference.RESULT)['reference']
    witness={r['key']:r for r in load(obs.RESULT)['records']}
    collected=[]
    for row in rows:
        k=row['slot']
        r=seen[k]
        if not r['place']:continue
        f=coverage.STORE/k
        check(digest(f/'seal.json')==r['seal'],'Changed practice')
        seal=load(f/'seal.json')
        verify(f,{key:seal[key] for key in ('admission.json','motion.npz','learner.bin')})
        m=unpack(f/'motion.npz')
        ids=np.flatnonzero(m['stage']==2)
        n=len(ids)
        raw=np.fromfile(f/'learner.bin','<f4').reshape(-1,FLOATS)[:n]
        check(n==r['place'] and np.all(np.diff(ids)==1) and r['lost'] is None,
              'Invalid or censored instruction')
        q=m['q'][ids]
        prev=m['targets'][ids-1]
        goal=np.asarray(DEST,np.float32)
        parameters=load(f/'admission.json')['measurement']['parameters'][:6]
        optical=predicted_frame(arm_frame,parameters,goal)
        motion=obs.reference.observed(f,ids,m,motion_frame)
        verify_row=witness[k]
        check(verify_row['group']==r['group'] and verify_row['onset']==r['onset'] and
              digest(motion[:verify_row['n']].tobytes())==verify_row['inputs'],'Feature drift')
        y=m['targets'][ids,7]
        expected=np.full(n,.002,np.float32)
        if r['onset'] is not None:expected[r['onset']:]=.04
        check(np.array_equal(y,expected),'Different instructor command')
        b=torch.as_tensor(raw[:,88:280].copy().reshape(n,3,64),device='cuda')
        qn=torch.as_tensor(q[:,7:],device='cuda')
        pn=torch.as_tensor(prev[:,7:],device='cuda')
        check(torch.equal(b[:,:,52:54],(qn/.04)[:,None].expand(-1,3,-1)) and
              torch.equal(b[:,:,54:56],(pn/.04)[:,None].expand(-1,3,-1)),'Finger mismatch')
        prior=[]
        for i,net in enumerate(models):
            # Only the jaw is reconstructed. The inverse Jacobian is outside that path.
            _,_,z=net.head(b[:,i],torch.as_tensor(goal,device='cuda')[None],
                   b.new_zeros(n,7,6),torch.as_tensor(optical,device='cuda')[None])
            prior.append(z[:,0])
        prior=torch.stack(prior,-1)
        check(torch.allclose(j.jaw(prior).mean(-1),torch.as_tensor(raw[:,7].copy(),device='cuda'),
                             atol=.00001,rtol=0),'P1 first row disagreement')
        collected.append((k,r['group'],motion,prior,qn.sum(-1),pn.sum(-1),y,r['onset']))
    return collected


def pack(examples,device='cuda'):
    n=max(len(e[2]) for e in examples)
    def padded(items):
        return torch.nn.utils.rnn.pad_sequence([torch.as_tensor(t,device=device) for t in items],batch_first=True)
    x=padded([obs.original.windows(torch.tensor(e[2]),8,False) for e in examples])
    base,q,prev,y=[padded([e[i] for e in examples]) for i in (3,4,5,6)]
    weight=padded([weights(e[-1],len(e[2])) for e in examples])
    check(len(examples)==93 and x.shape[:2]==(len(examples),n),'Incomplete population')
    return x,base,q,prev,y,weight


def features(base,signal,q,prev,arm):
    check(arm in ('no_previous','no_motion','combined'),'Unknown ablation')
    if arm=='no_previous':prev=torch.zeros_like(prev)
    if arm=='no_motion':signal=torch.zeros_like(signal)
    return components(base,signal,q[...,None].expand_as(base),prev[...,None].expand_as(base))


def fit(f,y,weight,buckets,cfg):
    check(len(buckets)==7 and f.shape[2:]==(3,5) and not f.requires_grad,'Unexpected optimization')
    theta=torch.nn.Parameter(JawFeature().coefficients.detach().to(f).expand(3,-1).clone())
    opt=torch.optim.AdamW([theta],lr=cfg['lr'],weight_decay=cfg['decay'],fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['floor'])
    check(theta.numel()==load(AUTH)['n'] and load(AUTH)['writable']==['coefficients'],'Scope drift')
    # Precompute independent, equal parent minibatch draws for each P1 member.
    all_ids=[]
    for seed in cfg['seeds']:
        rng=torch.Generator(device=f.device).manual_seed(seed)
        all_ids.append(torch.cat([g[torch.randint(len(g),(cfg['steps'],cfg['per_group']),
                              device=f.device,generator=rng)] for g in buckets],1))
    all_ids=torch.stack(all_ids,-1)
    positions=torch.arange(3,device=f.device)
    by_member=f.transpose(1,2)
    for ids in all_ids:
        opt.zero_grad(set_to_none=True)
        jaw,z=decode(by_member[ids,positions],theta[:,None])
        desired=y[ids]
        err=(jaw-desired)/.020
        loss=F.smooth_l1_loss(err,torch.zeros_like(err),beta=.15,reduction='none')
        loss=loss+.25*F.binary_cross_entropy_with_logits(z,(desired>=.0225).float(),reduction='none')
        value=(weight[ids]*loss).sum(-1).mean()
        value.backward()
        torch.nn.utils.clip_grad_norm_([theta],1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
    return theta.detach()


def metrics(commands,y,q,onset):
    gap=commands.mean(-1)*2000.
    request=gap>=45.
    at=torch.where(request)[0]
    first=int(at[0]) if len(at) else None
    pre=gap[:first]
    opened=torch.cumsum((q>=.045).long(),0)>0
    return dict(first=first,kind=obs.decision(first,onset),partial=bool(((pre>=16)&(pre<45)).any()),
                split=bool(((commands.min(-1).values<.0225)&(commands.max(-1).values>=.0225)).any()),
                reclosure=int((opened&~request).sum()),errors=int((request!=(y>=.0225)).sum()),
                suppressed=onset is not None and first is None)


def stats(rows,name):
    counts=Counter(r[name]['kind'] for r in rows)
    return dict(n=len(rows),labels=sum(r['n'] for r in rows),
                **{k:counts[k] for k in ('exact','early','missed','spurious','quiet')},
                **{k:sum(r[name][k] for r in rows) for k in
                       ('partial','split','reclosure','errors','suppressed')})


def summary(rows):
    check(len({r['key'] for r in rows})==len(rows)==93,'Missing episodes')
    arms=['parent',*load(PLAN)['models']]
    values={name:stats(rows,name) for name in arms}
    groups={g:{arm:stats([r for r in rows if r['group']==g],arm) for arm in arms}
            for g in sorted({r['group'] for r in rows})}
    wins=sum(x['combined']['exact']>=x['parent']['exact'] for x in groups.values())
    a=values['combined']
    n=a['exact']+a['early']+a['missed']
    check(len(groups)==8 and n==89 and a['spurious']+a['quiet']==4,'Wrong support')
    passed=bool(2*a['exact']>=n and a['early']<=.15*n and a['spurious']<=1 and
          a['partial']<values['parent']['partial'] and a['exact']>values['no_motion']['exact']
          and a['suppressed']==a['reclosure']==0 and a['errors']<=.01*a['labels'] and wins>=6)
    return dict(arms=values,groups=groups,noninferior= wins,permits_refit=passed)


def evaluate(write=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cfg=load(PLAN)
    examples=archive()
    table=[dict(key=e[0],group=e[1],n=len(e[2]),onset=e[-1]) for e in examples]
    x,base,q,prev,y,weight=pack(examples)
    groups=sorted({e[1] for e in examples})
    saved={}
    for fold,g in enumerate(groups):
        held=[i for i,e in enumerate(examples) if e[1]==g]
        buckets=[torch.tensor([i for i,e in enumerate(examples) if e[1]==group],device=x.device)
                 for group in groups if group!=g]
        nets=[]
        for seed in cfg['seeds']:
            net=obs.TemporalMargin(8).cuda()
            net.load_state_dict(torch.load(obs.STORE/'temporal'/f'{fold}-{seed}.pt',weights_only=True,
                                           map_location='cuda'))
            nets.append(net.eval().requires_grad_(False))
        signal=torch.stack([net(x) for net in nets],-1)
        for name in cfg['models']:
            f=features(base,signal,q,prev,name)
            path=STORE/name/f'{fold}.pt'
            if write and not path.exists():
                theta=fit(f,y,weight,buckets,cfg)
                publish(path,j.save_tensor(theta.cpu()))
            saved[str(path.relative_to(STORE))]=digest(path)
            theta=torch.load(path,map_location='cuda',weights_only=True)
            check(theta.shape==(3,5) and torch.isfinite(theta).all(),'Bad export')
            for i in held:
                r=table[i]
                n=r['n']
                commands,_=decode(f[i,:n],theta)
                check(name not in r,'Repeated row')
                r[name]=metrics(commands,y[i,:n],q[i,:n],r['onset'])
                r['parent']=metrics(j.jaw(base[i,:n]),y[i,:n],q[i,:n],r['onset'])
        print(fold,flush=True)
    result=summary(table)
    check(result['arms']['parent']['partial']==15 and result['arms']['parent']['exact']==9,
          'Different original commands')
    return dict(summary=result,records=table,checkpoints=saved,authority=digest(AUTH),
                 promotion=False,external=False,confirmation=False,live=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='fit':
        check(not RESULT.exists(),'Completed')
        result=evaluate(True)
        publish(RESULT,result)
        print(result['summary']['arms'],result['summary']['permits_refit'])
    elif sys.argv[1]=='verify':check(evaluate()==load(RESULT),'Replay drift')
    else:raise ValueError('Unknown command')


if __name__=='__main__':main()
