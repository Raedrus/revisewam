"""Offline quadratic calibration of the three existing learned jaw readouts."""
import sys
import time
import torch
from . import jaw_coordination as j
from .contracts import ROOT,HERE,DESIGN,check,load,digest,verify,hashes,publish,publish_once

PLAN=ROOT/'plans/revision-v22-jaw-projection.json'
AUTH=j.run.REPORT/'projection-authority.json'
RESULT=j.run.REPORT/'projection.json'
STORE=j.STORE.parent/'projection'


def inputs():
    j.verify_inputs()
    old=load(j.RESULT)
    check(old['authority']==digest(j.AUTH) and old['descriptor']==digest(j.DESCRIPTOR)
          and all(not v['passed'] for v in old['arms'].values()),'Invalid trigger')
    verify(j.STORE,old['snapshots'])
    for k,v in load(j.DESCRIPTOR)['data'].items():
        check(k in ('demo','practice') and v['sha']==digest(j.STORE/(k+'.pt')),'Changed inputs')
    return old


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and not any(cfg[k] for k in
        ('live','external','promotion','confirmation')) and not STORE.exists() and not RESULT.exists()
        and cfg['members']==load(j.PLAN)['members'],'Scope')
    old=inputs()
    files=[PLAN,DESIGN,j.RESULT,j.DESCRIPTOR,j.AUTH,j.PLAN,HERE/'jaw_projection.py',
           HERE/'tests/test_jaw_projection.py',HERE/'jaw_coordination.py']
    publish(AUTH,dict(sources=hashes(files),created=time.time_ns(),parent=load(j.AUTH)['parent'],
            writable=load(j.AUTH)['writable'],old=old['parent'],live=False,external=False,
            promotion=False,confirmation=False))


def grams(x,groups,mix):
    """Construct variance, common response, and common derivative quadratic forms."""
    ids=x['group']
    chosen=torch.zeros_like(ids,dtype=torch.float64)
    check(groups and len(set(groups))==len(groups) and 0<=mix<1,'Parent set')
    for g in groups:
        idx=ids==g
        check(idx.any(),'Empty parent')
        chosen[idx]=1./(len(groups)*int(idx.sum()))
    valid=x['valid']&(chosen[:,None]>0)
    weight=((1.-mix)*x['weight'].double()+mix*x['focus'].double())*valid
    sums=weight.sum(1,keepdim=True)
    check((sums[chosen>0]>0).all(),'Missing labels')
    weight=weight*chosen[:,None]/sums.clamp_min(1.e-15)
    h=6.*x['features'].double()
    features=h[valid]
    w=weight[valid].unsqueeze(1)
    mean=features.flatten(1)/3.
    M=mean.T@(mean*w)
    D=torch.block_diag(*[f.T@(f*w)/3. for f in features.unbind(1)])-M
    adjacent=valid[:,1:]&valid[:,:-1]
    dif=(h[:,1:][adjacent]-h[:,:-1][adjacent]).flatten(1)/3.
    T=dif.T@(dif*weight[:,1:][adjacent].unsqueeze(1))
    return D,M,T


def project(demo,practice,prior,groups,cfg):
    t=prior.double().flatten()
    d,m,s=[(a+b)/2 for a,b in zip(demo,grams(practice,groups,cfg['focus']),strict=True)]
    check(cfg['ridge']>0 and min(cfg['mean'],cfg['slope'])>=0,'Nonconvex')
    h=d+cfg['mean']*m+cfg['slope']*s+cfg['ridge']*torch.eye(len(t),dtype=t.dtype)
    h=.5*(h+h.T)
    grad=d@t
    delta=torch.cholesky_solve(-grad[:,None],torch.linalg.cholesky(h)).flatten()
    residual=float((h@delta+grad).abs().max())
    check(residual<1.e-9 and torch.isfinite(delta).all(),'Invalid projection')
    return (t+delta).reshape_as(prior).float(),dict(residual=residual,distance=float(delta.norm()),
                reduction=float(-grad@delta))


def metrics(x,z):
    base=j.measure(x,z)
    width=j.jaw(z)*2000
    opened=(width.mean(-1)>=45)&x['active']
    step=opened.float().argmax(1)
    idx=torch.where((step>0)&opened.any(1))[0]
    jump=z[idx,step[idx]]-z[idx,step[idx]-1]
    partial=(opened.cumsum(1)==0)&x['active']&(width.mean(-1)>=16)
    return dict(base,rise=torch.quantile(jump,.5,dim=0).tolist() if len(idx) else [0.]*3,
           dispersion=float(z.std(-1)[x['focus']>0].mean()),
           unanimous_partial_ticks=int((partial&(width.max(-1).values<45)).sum()))


def permitted(parent,held,demo):
    return bool(j.screen(parent,held,demo) and held['requests']==held['n'] and not held['post_reclose']
                and held['label_errors']<=.01*held['labels'] and len(held['rise'])==len(parent['rise'])==3
                and all(v>=.8*p>0 for p,v in zip(parent['rise'],held['rise'],strict=True)))


def evaluate(write=False):
    torch.set_num_threads(1)
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    old=inputs()
    cfg=load(PLAN)
    demo,practice=[torch.load(j.STORE/(k+'.pt'),weights_only=True,map_location='cpu')
                   for k in ('demo','practice')]
    models,_=j.diagnosis.load_models()
    check(auth['parent']==j.run.components()[1],'Parent drift')
    prior=j.readout(models).cpu()
    original=j.logits(practice['features'],prior)
    parent=metrics(practice,original)
    check(j.measure(practice,original)==old['parent'],'Original discrepancy')
    parts=sorted(set(practice['group'].tolist()))
    teachers=sorted(set(demo['group'].tolist()))
    check(len(parts)==len(teachers)==4,'Incomplete folds')
    dg=grams(demo,teachers,cfg['focus'])
    oof=torch.full_like(original,float('nan'))
    prior_arms={k:torch.full_like(original,float('nan')) for k in old['arms']}
    solves={}
    for fold in [*parts,None]:
        group=[p for p in parts if p!=fold]
        theta,diagnostic=project(dg,practice,prior,group,cfg)
        solves[str(fold)]=dict(diagnostic,groups=group,sha=digest(theta.numpy().tobytes()))
        if fold is None:break
        sub=practice['group']==fold
        h=practice['features'][sub]
        oof[sub]=j.logits(h,theta)
        for arm,y in prior_arms.items():
            weights=[torch.load(j.STORE/'optimizers'/arm/f'{fold}-{seed}.pt',weights_only=True,
                          map_location='cpu') for seed in load(j.PLAN)['optimizer_seeds']]
            y[sub]=j.logits(h,torch.stack(weights).mean(0))
    check(torch.isfinite(oof).all(),'Missing predictions')
    comparative={k:metrics(practice,v) for k,v in prior_arms.items()}
    check(all(j.measure(practice,v)==old['arms'][k]['held'] for k,v in prior_arms.items()),'Old results')
    held=metrics(practice,oof)
    teacher=metrics(demo,j.logits(demo['features'],theta))
    files={}
    for i,seed in enumerate(cfg['members']):
        name=f'P1-{seed}/place.pt'
        path=STORE/name
        expected=j.export_state(models[i],theta[i])
        if write and not path.exists():publish(path,j.save_tensor(expected))
        got=torch.load(path,map_location='cpu',weights_only=True)
        check(got.keys()==expected.keys() and all(torch.equal(value,got[k]) for k,value in expected.items()),
              'Row export changed')
        files[name]=digest(path)
    if write:publish_once(STORE/'bundle.json',files)
    check(load(STORE/'bundle.json')==files,'Invalid bundle')
    return dict(authority=digest(AUTH),parent=parent,old=comparative,solves=solves,held=held,
        teacher=teacher,weights=files,development=permitted(parent,held,teacher),
        promotion=False,live=False,external=False,confirmation=False)


if __name__=='__main__':
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='fit':
        check(not RESULT.exists(),'Completed')
        result=evaluate(True)
        publish(RESULT,result)
        print(result['held'],result['teacher'],result['development'])
    elif sys.argv[1]=='verify':
        check(evaluate()==load(RESULT),'Projection drift')
    else:raise ValueError('Unknown mode')
