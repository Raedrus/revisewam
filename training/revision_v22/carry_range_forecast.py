"""Lock extrapolations of the previous frozen response map before arrival readout.

Only the recorded lift packet and two requested components are available to the
predictor. Applying this map outside its original diamond is a diagnostic only.
"""
from pathlib import Path
import time
import sys
import numpy as np
from training.revision_v2.replay import camera,unpack
from training.revision_v2.contracts import DEST
from . import carry_range as t,carry_range_audit as audit,fit_identified as old
from .contracts import ROOT,HERE,check,load,publish,digest,verify,hashes

AUTH=t.REPORT/'forecast-authority.json'
LOCK=t.REPORT/'locked-forecast.json'
RESULT=t.REPORT/'forecast-errors.json'


def register():
    check(not t.ledger.locked(t.CYCLE).exists() and not t.RESULT.exists(),'Late registration')
    t.jobs()
    paths=[t.AUTH,t.PLAN,t.SCHEDULE,audit.LOCK,HERE/'carry_range_forecast.py',old.VERDICT,old.WEIGHTS,
           HERE/'tests/test_carry_range_forecast.py']
    publish(AUTH,dict(sources=hashes(paths),created=time.time_ns(),training=False,external=False,
        scope='Supplementary sensor-only check registered during collection before exposure to results. '
              'Predict X and pitch on actual perturbations with original lift map. Compare the frozen '
              'zero-command forecast on identical rows. Extrapolations are diagnostic only.'))


def forecast(pred,command,matrix):
    if 'reason' in pred:return dict(reason=pred['reason'])
    zero=np.asarray(pred['prediction'],float)
    u=np.asarray(command,float)
    check(zero.shape==u.shape==(2,) and matrix.shape==(2,2) and
          np.isfinite(np.r_[zero,u,matrix.flatten()]).all(),'Bad frozen response')
    return dict(zero=zero.tolist(),prediction=(zero+matrix@u).tolist(),
                extrapolation=bool(abs(u[0])/2+abs(u[1])/4>1.000001),command=u.tolist())


def predict():
    verify(ROOT,load(AUTH)['sources'])
    rows=t.jobs()
    book=t.ledger.authorize(t.CYCLE,t.previous())
    motor=load(old.WEIGHTS)
    check(digest(old.WEIGHTS)==load(old.VERDICT)['model'],'Prior changed')
    gain=np.array(motor['coefficient'])[-2:].T
    data={}
    with t.roll.instruments.isolated(motor=motor) as sensor:
        for r in rows:
            f=t.STORE/r['slot']
            check(digest(f/'seal.json')==book.sources[f.name].payload,'Unknown sample')
            seal=load(f/'seal.json')
            for k in ('outcome.json','motion.npz'):check(seal[k]==digest(f/k),'Archive drift')
            k=load(f/'outcome.json')['boundaries'].get('lift')
            if k is None:
                data[f.name]=dict(reason='no_lift')
                continue
            h=unpack(f/'motion.npz')['q'][k-4:k+1].copy()
            if not t.executor.lift_ok(h[-1]):
                data[f.name]=dict(reason='failed_lift')
                continue
            for key in ('lift-wrist.png','lift-workspace.png'):check(seal[key]==digest(f/key),'Image drift')
            w,s=camera(f/'lift-wrist.png'),camera(f/'lift-workspace.png')
            extra=t.perturb(t.reference(w),r['arm'])
            if extra is None:
                data[f.name]=dict(reason='range_stop')
                continue
            data[f.name]=forecast(sensor('lift',w,s,h)['both'],extra,gain)
    return dict(data=data,head=book.head,authority=digest(AUTH),training=False,external=False)


def metrics(observations):
    if not observations:return dict(n=0)
    delta=np.asarray(observations)
    errors=abs(delta[:,:2]-delta[:,2,None])
    return dict(n=len(delta),command_mae=errors[:,0].mean(0).tolist(),zero_mae=errors[:,1].mean(0).tolist(),
                median_signed_error=np.median(delta[:,0]-delta[:,2],axis=0).tolist(),
                better=(errors[:,0]<errors[:,1]).sum(0).tolist())


def compare():
    data=load(LOCK)
    result=load(t.RESULT)
    check(result['head']==data['head'] and data['authority']==digest(AUTH) and
          set(data['data'])=={r['slot'] for r in result['records']},'Unbound comparison')
    paired={}
    for r in result['records']:
        estimate=data['data'][r['slot']]
        if 'reason' in estimate or not r['arrival'] or 'tab' not in r['arrival']:continue
        check(r['extra']==estimate['command'],'Different command')
        target=np.subtract(r['arrival']['tab'],[1000.*DEST[0],0.]).tolist()
        paired[r['slot']]=[estimate['prediction'],estimate['zero'],target]
    sets={name:metrics([paired[r['slot']] for r in result['records'] if r['slot'] in paired and r['arm']==name])
          for name in t.ARMS}
    return dict(by_arm=sets,known=len(paired),assigned=len(data['data']),
                extrapolated=sum(data['data'][s]['extrapolation'] for s in paired),lock=digest(LOCK),
                result=digest(t.RESULT),external=False,training=False,promotion=False)


if __name__=='__main__':
    op=sys.argv[1]
    if op=='register':register()
    elif op=='predict':
        check(not t.RESULT.exists(),'Readout already exposed')
        publish(LOCK,predict())
    elif op=='compare':publish(RESULT,compare())
    else:raise ValueError('Unrecognized operation')
