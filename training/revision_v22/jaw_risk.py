"""Evaluate the independent effects of risk-set weighting and probability averaging."""
import sys
import time
import torch
from . import temporal_jaw as j
from .contracts import ROOT,HERE,DESIGN,OUT,check,load,verify,digest,hashes,publish

PLAN=ROOT/'plans/revision-v22-jaw-risk.json'
AUTH=j.obs.REPORT/'risk-authority.json'
RESULT=j.obs.REPORT/'risk-result.json'
STORE=OUT/'jaw-risk'
ARMS=('phase_individual','phase_pooled','event_individual','event_pooled','event_no_motion')


def register():
    cfg=load(PLAN)
    prior=load(j.RESULT)
    check(not STORE.exists() and not RESULT.exists() and cfg['design']==digest(DESIGN)
          and tuple(cfg['conditions'])==ARMS and prior['summary']==j.summary(prior['records']) and
          not prior['summary']['permits_refit'] and load(j.obs.RESULT)['summary']['offline_study'] and
          not any(cfg[k] for k in ('live','confirmation','external','promotion')),'No intervention scope')
    verify(ROOT,load(j.AUTH)['sources'])
    verify(j.STORE,prior['checkpoints'])
    files=[PLAN,DESIGN,j.AUTH,j.PLAN,j.RESULT,HERE/'temporal_jaw.py',HERE/'motion_readout.py',
           HERE/'tests/test_jaw_risk.py',HERE/'jaw_risk.py']
    publish(AUTH,dict(sources=hashes(files),created=time.time_ns(),n=15,live=False,confirmation=False,
            external=False,promotion=False,writable=['coefficients']))


def at_risk(n,onset):
    check(n>0 and (onset is None or 0<=onset<n),'Invalid request')
    weight=torch.ones(n)
    if onset is not None and onset+1<n:
        weight[onset+1:]/=n-onset-1
    return weight*.25


def share(logits):
    check(logits.shape[-1]==3,'Expected three independent probability forecasts')
    mean=logits.sigmoid().mean(-1,keepdim=True)
    return torch.logit(mean,eps=1.e-6).expand_as(logits)


def summary(table):
    check(len(table)==len({r['key'] for r in table})==93,'Missing episodes')
    arms={a:j.stats(table,a) for a in ('parent',*ARMS)}
    proposal=[dict(r,combined=r['event_pooled'],no_previous=r['event_individual'],
                   no_motion=r['event_no_motion']) for r in table]
    # Reuse the original screen without giving either intermediate control eligibility.
    base=j.summary(proposal)
    earlier=arms['phase_individual']
    current=arms['event_pooled']
    improved=current['partial']<earlier['partial'] and current['spurious']<earlier['spurious']
    return dict(arms=arms,previous_criteria=base['permits_refit'],noninferior=base['noninferior'],
                permits_refit=bool(base['permits_refit'] and improved))


def evaluate(write=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    verify(ROOT,load(AUTH)['sources'])
    cfg=load(j.PLAN)
    old=load(j.RESULT)
    verify(j.STORE,old['checkpoints'])
    records={r['key']:r for r in old['records']}
    examples=j.archive()
    table=[dict(key=e[0],group=e[1],n=len(e[2]),onset=e[-1],parent=records[e[0]]['parent']) for e in examples]
    x,base,q,prev,y,phase=j.pack(examples)
    risk=torch.nn.utils.rnn.pad_sequence([at_risk(r['n'],r['onset']) for r in table],batch_first=True).cuda()
    check(phase.shape==risk.shape and torch.equal(phase>0,risk>0),'Different target support')
    parents=sorted({e[1] for e in examples})
    files={}
    for fold,g in enumerate(parents):
        held=[i for i,r in enumerate(table) if r['group']==g]
        bins=[torch.tensor([i for i,r in enumerate(table) if r['group']==p],device='cuda')
              for p in parents if p!=g]
        signals=[]
        for seed in cfg['seeds']:
            net=j.obs.TemporalMargin(8).cuda()
            net.load_state_dict(torch.load(j.obs.STORE/'temporal'/f'{fold}-{seed}.pt',
                                          weights_only=True,map_location='cuda'))
            signals.append(net.eval().requires_grad_(False)(x))
        independent=torch.stack(signals,-1)
        common=share(independent)
        for arm in ARMS:
            mode='no_motion' if arm=='event_no_motion' else 'combined'
            features=j.features(base,common if arm.endswith('pooled') else independent,q,prev,mode)
            weight=phase if arm.startswith('phase') else risk
            path=STORE/arm/f'{fold}.pt'
            if write and not path.exists():
                theta=j.fit(features,y,weight,bins,cfg)
                publish(path,j.j.save_tensor(theta.cpu()))
            files[str(path.relative_to(STORE))]=digest(path)
            theta=torch.load(path,map_location='cuda',weights_only=True)
            check(theta.shape==(3,5) and torch.isfinite(theta).all(),'Invalid readout')
            if arm=='phase_individual':
                old_theta=torch.load(j.STORE/'combined'/f'{fold}.pt',map_location='cuda',weights_only=True)
                check(torch.equal(theta,old_theta),'Previous readout could not be reproduced')
            for i in held:
                r=table[i]
                n=r['n']
                cmd,_=j.decode(features[i,:n],theta)
                r[arm]=j.metrics(cmd,y[i,:n],q[i,:n],r['onset'])
                if arm=='phase_individual':
                    check(r[arm]==records[r['key']]['combined'],'Different prior predictions')
        print('verified fold',fold,flush=True)
    return dict(records=table,summary=summary(table),checkpoints=files,authority=digest(AUTH),
           live=False,external=False,promotion=False,confirmation=False)


def main():
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='fit':
        check(not RESULT.exists(),'Already completed')
        result=evaluate(True)
        publish(RESULT,result)
        print(result['summary'])
    elif sys.argv[1]=='verify':check(evaluate()==load(RESULT),'Different evidence')
    else:raise ValueError('Unknown command')


if __name__=='__main__':main()
