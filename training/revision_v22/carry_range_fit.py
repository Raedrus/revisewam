"""Conditional M2 system identification. A failed reach test closes access to the fit."""
from collections import Counter
import sys
import time
import numpy as np
from training.revision_v2.replay import camera
from training.revision_v2.contracts import DEST
from training.revision_v21 import opening
from . import carry_range as t,carry_range_audit as audit,carry_range_forecast as forecast
from . import carry_range_model as model,fit_identified as old
from .contracts import ROOT,OUT,HERE,DESIGN,check,load,hashes,verify,digest,publish

PLAN=ROOT/'plans/revision-v22-carry-range-fit.json'
AUTH=t.REPORT/'conditional-fit.json'
RESULT=t.REPORT/'fit-verdict.json'
MODEL=OUT/'carry-range'/'response.json'


def register():
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and tuple(cfg['controls'])==model.CONTROLS and
          cfg['sources']==dict(carry_response_fit=120,actor_rollin_fit=96) and
          not any(cfg[k] for k in ('live','external','promotion','confirmation')) and not t.RESULT.exists()
          and not t.ledger.locked(t.CYCLE).exists(),'Invalid or late fit authorization')
    files=[PLAN,t.AUTH,t.PLAN,audit.LOCK,forecast.AUTH,DESIGN,HERE/'carry_range_fit.py',
           HERE/'carry_range_model.py',HERE/'tests/test_carry_range_fit.py',old.VERDICT,old.REG,
           old.RESULT,old.AUTH,old.WEIGHTS,opening.FIT,HERE/'fit_identified.py']
    publish(AUTH,dict(sources=hashes(files),created=time.time_ns(),conditional=True,live=False,external=False))


def fit_block(x,prior,u,y,blocks):
    n=len(x)
    check(x.shape==(n,4) and prior.shape==u.shape==(n,2) and y.shape==(n,3)
          and len(blocks)==n and np.isfinite(np.c_[x,prior,u,y]).all(),'Incomplete practice data')
    check(np.all((abs(u/np.array([2.,4.])).sum(1)<=1.000001)|
          ((u[:,0]>=-4.5)&(u[:,0]<=0)&np.isin(u[:,1],(0.,7.5)))),'Unregistered perturbation')
    _,keys,counts=np.unique(blocks,return_inverse=True,return_counts=True)
    weights=np.sqrt(n/len(counts)/counts[keys])[:,None]
    features=np.c_[np.ones(n),x,u]*weights
    errors=(y-np.c_[prior,np.zeros(n)])*weights
    ridge=np.diag([0.,.1,.1,.1,.1,.05,.05])
    coef=np.linalg.solve(features.T@features+ridge,features.T@errors)
    replica=np.linalg.lstsq(np.vstack([features,np.sqrt(ridge)]),np.vstack([errors,np.zeros((7,3))]),rcond=None)[0]
    check(np.max(abs(coef-replica))<1e-9,'Fit reproduction failed')
    gain=coef[-2:,:2].T
    return coef,bool(min(np.diag(gain))>.25 and np.linalg.cond(gain)<10.)


def ensure_gate(result):
    check(not result['external'] and not result['promotion'] and not result['confirmation'] and
          result['authority']==digest(t.AUTH) and result['readout']==digest(audit.LOCK) and
          result['summary']==audit.summarize(result['records']),'Unbound gate')
    return result['summary']['permits_response_fit']


def examples(result):
    check(ensure_gate(result),'No permission to train')
    previous=load(old.RESULT)
    verify(ROOT,load(old.REG)['sources'])
    check(previous['eligible_for_two_axis_fit'] and previous['n']==120 and
          previous['lock']==digest(old.LOCK) and load(old.VERDICT)['model']==digest(old.WEIGHTS),
          'Unverified original practice')
    original=load(old.WEIGHTS)
    endpoint=original['endpoint']
    data=[]
    charges=Counter()
    def add(f,sample,group,source):
        check(sample['seal']==digest(f/'seal.json'),'Changed practice archive')
        charges[source]+=1
        if not all(sample[k] and 'relative' in sample[k] for k in ('lift','arrival')):return
        wrist=f/'lift-wrist.png'
        check(digest(wrist)==load(f/'seal.json')[wrist.name],'Unverified lift image')
        prior,x=model.optical_features(camera(wrist),dict(parameters=sample['lift']['relative']),endpoint)
        y=np.subtract(sample['arrival']['tab'],[1000.*DEST[0],0.])
        slip=np.linalg.norm(np.subtract(sample['lift']['relative'][:3],sample['arrival']['relative'][:3]))
        data.append((x,prior,sample['extra'],np.r_[y,slip],group,source))
    for row in old.jobs():
        path=old.STORE/(row['slot']+'.json')
        check(row['role']=='carry_response_fit' and digest(path)==previous['cases'][row['slot']],'Ineligible source')
        add(old.BASE/row['slot'],load(path),row['group'],row['role'])
    book=t.ledger.authorize(t.CYCLE,t.previous())
    check(book.head==result['head'] and set(book.sources)=={r['slot'] for r in result['records']},'Unbound panel')
    for sample in result['records']:
        slot=sample['slot']
        a=book.slots[slot]
        check(a.role=='actor_rollin_fit' and a.parent==sample['group'] and
              book.sources[slot].payload==sample['seal'],'Wrong lane or source')
        add(t.STORE/slot,sample,a.parent,a.role)
    check(dict(charges)==load(PLAN)['sources'],'Missing start')
    return tuple(map(np.asarray,zip(*data,strict=True)))


def solve(data,original):
    x,prior,u,y,parents,sources=data
    new=sources=='actor_rollin_fit'
    check(set(sources)=={'actor_rollin_fit','carry_response_fit'} and len(set(parents[~new]))==12 and
          len(set(parents[new]))==6 and len(set(parents))==18 and np.sum(~new)==110,'Missing practice parent')
    beta,stable=fit_block(x,prior,u,y,parents)
    oof=np.empty_like(y)
    zero=np.empty_like(prior)
    for g in sorted(set(parents)):
        train=parents!=g
        b,ok=fit_block(x[train],prior[train],u[train],y[train],parents[train])
        stable=stable and ok
        test=~train
        base=np.c_[prior[test],np.zeros(sum(test))]+np.c_[np.ones(sum(test)),x[test]]@b[:-2]
        zero[test]=base[:,:2]
        oof[test]=base+u[test]@b[-2:]
    mae=abs(y-oof).mean(0)
    blind=abs(y[:,:2]-zero).mean(0)
    raw=abs(y[:,:2]-prior).mean(0)
    old_pred=prior+np.c_[np.ones(len(x)),x,u]@np.asarray(original['coefficient'])
    eligible=bool(stable and np.all(mae[:2]<blind) and np.all(mae[:2]<raw))
    avg=y[(u==0).all(1),:2].mean(0)
    constant=model.inverse(beta[-2:,:2].T,avg)
    info=dict(n=len(x),sources=dict(Counter(sources.tolist())),parents=len(set(parents)),stable=stable,
              held_parent_mae=mae.tolist(),blind_mae=blind.tolist(),raw_mae=raw.tolist(),
              new_held_parent_mae=abs(y[new]-oof[new]).mean(0).tolist(),
              new_old_map_mae=abs(y[new,:2]-old_pred[new]).mean(0).tolist(),
              gain=beta[-2:,:2].T.tolist(),eligible=eligible)
    # Only anonymous sensor support and fitted parameters. No trial identifiers,
    # input targets, task labels or hidden setup are part of a proposal.
    candidate=dict(original=original['coefficient'],original_support=original['support'],
           radius=original['radius'],endpoint=original['endpoint'],coefficient=beta.tolist(),
           commands=u.tolist(),block=np.unique(parents,return_inverse=True)[1].tolist(),
           support=x.tolist(),constant=constant.tolist(),delta=load(opening.FIT)['delta_mm']['arrival'])
    return info,candidate if eligible else None


def evaluate():
    verify(ROOT,load(AUTH)['sources'])
    verify(ROOT,load(audit.LOCK)['sources'])
    t.jobs()
    result=load(t.RESULT)
    verdict=dict(authority=digest(AUTH),practice=digest(t.RESULT),external=False,promotion=False,
                 live=False,confirmation=False)
    if not ensure_gate(result):return dict(verdict,trained=False,reason='response_gate_closed'),None
    info,params=solve(examples(result),load(old.WEIGHTS))
    return dict(verdict,trained=True,stats=info),params


def run():
    verdict,model_data=evaluate()
    if model_data is not None:publish(MODEL,model_data)
    publish(RESULT,dict(verdict,model=digest(MODEL) if model_data is not None else None))


if __name__=='__main__':{'register':register,'run':run}[sys.argv[1]]()
