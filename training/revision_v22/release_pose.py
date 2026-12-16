"""Learn a PLACE context from fit-only encoder targets. No actuation or seating labels."""
import sys
import time
import numpy as np
from scipy.spatial.transform import Rotation
from training.revision_v2.contracts import DEST
from training.revision_v2.features import robot
from training.revision_v2.replay import unpack
from training.revision_v21.journal import consumed
from . import clearance_demo as d,clearance_replay as replay
from .contracts import check,digest,load,verify,ROOT,HERE,DESIGN,hashes,publish

PLAN=ROOT/'plans/revision-v22-release-pose.json'
LOCK=d.DESTINATION/'pose-authority.json'
RESULT=d.DESTINATION/'pose-probe.json'
SCALE=np.array([1000.]*3+[180./np.pi]*3)
BASE=np.array([*DEST[:2],0.,0.,0.,DEST[2]])


def register():
    cfg=load(PLAN)
    check(not RESULT.exists() and not d.RESULT.exists() and cfg['design']==digest(DESIGN) and
          cfg['role']=='demo_fit' and not any(cfg[k] for k in ('promotion','confirmation','live','external')),
          'Invalid or late enrollment')
    files=[PLAN,DESIGN,HERE/'release_pose.py',HERE/'tests/test_release_pose.py',
           d.AUTH,d.SCHEDULE,replay.LOCK,ROOT/'training/revision_v2/features.py']
    publish(LOCK,dict(sources=hashes(files),time_ns=time.time_ns(),role=cfg['role'],additional_live_starts=0))


def features(z):
    check(z.ndim==2 and z.shape[1]==6 and np.isfinite(z).all(),'Invalid observations')
    a,b=np.triu_indices(6)
    return np.c_[z,z[:,a]*z[:,b]]


def fit(x,y):
    check(len(x)==len(y)>0 and y.shape[1:]==(6,) and np.isfinite(y).all(),'Missing release target')
    mean=x.mean(0)
    sd=x.std(0).clip(1.)
    f=features((x-mean)/sd)
    a=f.mean(0)
    b=y.mean(0)
    f=f-a
    w=np.linalg.solve(f.T@f+.01*np.eye(f.shape[1]),f.T@(y-b))
    return dict(mean=mean.tolist(),scale=sd.tolist(),weight=w.tolist(),bias=(b-a@w).tolist())


def predict(model,x):
    z=(np.asarray(x,np.float64)-model['mean'])/model['scale']
    return features(z)@np.asarray(model['weight'])+model['bias']


def extract(folder):
    gate=load(folder/'admission.json')
    m=unpack(folder/'motion.npz')
    start=gate['tick']
    check(gate['decision']['admit'] is True and start==np.flatnonzero(m['stage']==2)[0],'Wrong entry')
    t=np.flatnonzero((m['stage']==2)&(m['targets'][:,7:].sum(1,dtype=np.float64)>=.045))
    if not len(t):return None
    # No future samples, including q[t+1], appear on the predictor side.
    p=np.asarray(gate['measurement']['parameters'][:6],np.float64)
    begin,target=[(robot(m['q'][i])[0]-BASE)*SCALE for i in (start,t[0])]
    return p,begin,target


def errors(y,pred):
    a,b=(Rotation.from_rotvec(v[:,3:],degrees=True) for v in (y,pred))
    return np.c_[np.linalg.norm((y-pred)[:,:2],axis=1),abs(y[:,2]-pred[:,2]),
                 np.rad2deg((a*b.inv()).magnitude())]


def folds(data):
    groups=np.array([g for g,_ in data])
    check(len(set(groups))==4,'Missing teacher group')
    x,q,y=map(np.stack,zip(*(v for g,v in data)))
    pred={k:np.zeros_like(y) for k in ('optical','entry','constant','rotated')}
    for g in sorted(set(groups)):
        test=groups==g
        check(test.sum()>=2,'Cannot rotate one held-out input')
        model=fit(x[~test],y[~test])
        pred['optical'][test]=predict(model,x[test])
        pred['rotated'][test]=predict(model,np.roll(x[test],1,axis=0))
        pred['entry'][test]=predict(fit(q[~test],y[~test]),q[test])
        pred['constant'][test]=y[~test].mean(0)
    stats={}
    for k,v in pred.items():
        err=errors(y,v)
        stats[k]=dict(median=np.median(err,axis=0).tolist(),p90=np.quantile(err,.9,axis=0).tolist(),
                      max=err.max(axis=0).tolist())
    ok=max(stats['optical']['p90'])<=1.5 and all(stats['optical']['median'][0]<stats[k]['median'][0]
                                             for k in ('entry','rotated','constant'))
    return dict(n=len(y),groups=4,errors=stats,passed=ok),fit(x,y)


def run():
    verify(ROOT,load(LOCK)['sources'])
    rows=d.jobs()
    teacher=load(d.RESULT)
    upstream=load(replay.RESULT)
    check(teacher['assigned']==upstream['assigned']==len(rows)==112 and
          teacher['authority']==digest(d.AUTH) and upstream['authority']==digest(replay.LOCK)
          and not teacher['physical_grade'] and not teacher['policy_eval'],'Unverified training records')
    samples={arm:[] for arm in d.teacher.ARMS}
    for r,v,c in zip(rows,teacher['rows'],upstream['records'],strict=True):
        f=d.BASE/'slots'/r['slot']
        check(r['role']=='demo_fit' and consumed(f,r,digest(d.AUTH)) and v['slot']==f.name==c['slot']
              and digest(f/'seal.json')==v['seal']==c['seal'],'Wrong source')
        if not c['teacher']:continue
        sample=extract(f)
        if sample is not None:samples[r['teacher']].append((r['group'],sample))
    scores={}
    frozen=None
    for arm,data in samples.items():
        if len({g for g,x in data})<4 or min(sum(g==h for h,x in data) for g,x in data)<2:
            scores[arm]=dict(n=len(data),passed=False,reason='insufficient_groups')
            continue
        scores[arm],model=folds(data)
        if scores[arm]['passed'] and arm==teacher['refit_evidence']:
            frozen=dict(arm=arm,model=model)
    publish(RESULT,dict(authority=digest(LOCK),demo=digest(d.RESULT),replay=digest(replay.RESULT),
                 population=len(rows),role='demo_fit',scores=scores,context=frozen,promotion=False))
    print('Eligible for separate fit only',frozen and frozen['arm'])


if __name__=='__main__':
    {'register':register,'probe':run}[sys.argv[1]]()
