"""Fit only following the complete signed-intervention readout."""
import torch
import numpy as np
from scipy.spatial.distance import cdist
from training.revision_v2.replay import camera
from training.revision_v21 import opening
from .contracts import (ROOT,HERE,OUT,REPORT,DESIGN,digest,serial,load,publish,check,
                        hashes,publish_once)
from .response import AUTH,BASE,jobs
from .response_score import RESULT,STORE,LOCK
from .identified import regress,optical_features,goal_request

PLAN=ROOT/'plans/revision-v22-carry-fit.json'
REG=REPORT/'carry-fit-authorization-r2.json'
WEIGHTS=OUT/'carry-adapter.json'
VERDICT=REPORT/'carry-fit.json'


def register():
    cfg=load(PLAN)
    check(cfg['authority']==digest(AUTH) and cfg['design']==digest(DESIGN) and
          not cfg['confirmation'] and cfg['role']=='carry_response_fit','Authority')
    publish_once(REG,dict(sources=hashes([PLAN,AUTH,LOCK,HERE/'fit_identified.py',HERE/'carry_adapter.py',HERE/'identified.py',
             ROOT/'training/revision_v2/actors.py',ROOT/'training/revision_v2/features.py',
             REPORT/'carry-fit-supersession.json',
             HERE/'response_score.py',opening.folder('arrival')/'carry.pt',
             ROOT/'training/revision_v21_repair/contour.py']),confirmation=False))


def run():
    from training.revision_v2.contracts import verify
    verify(ROOT,load(REG)['sources'])
    full=load(RESULT)
    check(full['lock']==digest(LOCK) and full['n']==120 and full['eligible_for_two_axis_fit'],
          'No permission for two-axis fit')
    endpoint=torch.load(opening.folder('arrival')/'carry.pt',map_location='cpu',
                        weights_only=True)['endpoint'][:,0].double().numpy()
    pairs=[]
    for row in jobs():
        f=BASE/row['slot']
        p=STORE/(row['slot']+'.json')
        sample=load(p)
        check(digest(p)==full['cases'][row['slot']] and sample['seal']==digest(f/'seal.json')
              and row['role']=='carry_response_fit','Unbound fit record')
        if not all(sample[k] and 'relative' in sample[k] for k in ('lift','arrival')):
            continue
        wrist=f/'lift-wrist.png'
        check(load(f/'seal.json')[wrist.name]==digest(wrist),'Changed practice RGB')
        prior,features=optical_features(camera(wrist),dict(parameters=sample['lift']['relative']),endpoint)
        outcome=np.array(sample['arrival']['tab'])-[340.,0.]
        pairs.append((features,prior,sample['extra'],outcome,row['group']))
    X,prior,u,y,groups=map(np.asarray,zip(*pairs,strict=True))
    check(len(X)>=60 and len(set(groups))==12 and len(set(map(tuple,u)))==5,'Insufficient support')
    B,err=regress(X,prior,u,y,groups)
    gain=B[-2:].T
    eligible=bool(min(np.diag(gain))>.25 and np.linalg.cond(gain)<10)
    oof=np.empty_like(y)
    distance=np.empty(len(X))
    for g in sorted(set(groups)):
        tr=groups!=g
        beta,_=regress(X[tr],prior[tr],u[tr],y[tr],groups[tr])
        oof[~tr]=prior[~tr]+np.column_stack([np.ones(sum(~tr)),X[~tr],u[~tr]])@beta
        distance[~tr]=cdist(X[~tr],X[tr]).min(1)
    zero=(u==0).all(1)
    constant=goal_request(B,y[zero].mean(0),'both')
    model=dict(endpoint=endpoint.tolist(),coefficient=B.tolist(),support=X.tolist(),
               radius=float(distance.max()),constant=constant.tolist())
    if eligible:
        publish_once(WEIGHTS,model)
    report=dict(registered=digest(REG),readout=digest(RESULT),eligible=eligible,
              model=digest(WEIGHTS) if eligible else None,n=len(X),parents=len(set(groups)),
              response=gain.tolist(),condition=float(np.linalg.cond(gain)),replica_delta=err,
              oof_mae=np.mean(np.abs(oof-y),0).tolist(),baseline_mae=np.mean(abs(prior-y),0).tolist(),
              scope='Only practice predictions. No qualification, ranking or seating claim.')
    publish_once(VERDICT,report)
    print(report)


if __name__=='__main__':
    import sys
    {'register':register,'fit':run}[sys.argv[1]]()
