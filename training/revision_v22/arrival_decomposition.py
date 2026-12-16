"""Read-only, post-lock audit of the sensor-only arrival geometry at two grasp heights.

Decompose an *observed* error. Never treat the observed grasp as available at lift.
"""
from collections import Counter
import sys
import numpy as np
from training.revision_v2.policy import models
from training.revision_v21 import opening
from . import completion_live as t
from .contracts import ROOT,HERE,load,digest,verify,hashes,check,publish

REPORT=ROOT/'reports/revision-v22-arrival-audit-20261215'
RESULT=REPORT/'observations.json'


def components(goal,tip,rotation,held,station):
    """All terms in mm. This is an exact accounting identity, not an action substitution."""
    centre=rotation@(np.asarray(held)*[1.,-1.,-1.])
    track=tip[:2]-goal
    residual=goal+centre[:2]-station
    actual=tip[:2]+centre[:2]-station
    check(np.allclose(track+residual,actual,rtol=0.,atol=1e-9),'Broken decomposition')
    return dict(track=track.tolist(),offset=centre[:2].tolist(),residual=residual.tolist(),
                arrival=actual.tolist(),norm=float(np.linalg.norm(actual)))


def extract(r,book,actor):
    f=t.STORE/r['slot']
    check(r['seal']==digest(f/'seal.json')==book.sources[f.name].payload,'Changed trial')
    seal=load(f/'seal.json')
    verify(f,seal)
    info=load(f/'outcome.json')
    check(info['role']=='actor_valid' and info['carry_variant']=='both','Wrong source')
    row=dict(slot=f.name,group=r['group'],rack=r['layout'],goal=r['goal'],entered=r['entry'])
    step=info['boundaries'].get('arrival')
    if step is None:return dict(row,reason='upstream_'+r['status'])
    m=t.unpack(f/'motion.npz')
    cmd=np.fromfile(f/'motor.bin',t.executor.LOG)
    evidence=load(f/'admission.json')
    check(step==evidence['tick'] and cmd[step-1]['stage']==1 and
          evidence['decision']['admit']==info['arrived'],'Detached evidence')
    q=m['q'][step]
    tip,rotation,_=t.tip_pose(q)
    raw=cmd[step-1]['raw'][88:152]
    check(np.array_equal(raw[-2:],cmd[info['boundaries']['lift']]['raw'][150:152]),
          'Changed endpoint during CARRY')
    # This is the goal recovered from the actual packet and the same fixed
    # normalization buffers and supported goal request used by CarryGoal.decode.
    base=raw[-2:]*actor.pose_scale[:2].numpy()+actor.pose_mean[:2].numpy()
    target=base.copy()
    target[0]+=np.float32(info['requested_extra'][0]*.001)
    public=np.asarray(t.DEST[:2],np.float64)*1000.
    requested=target.astype(np.float64)*1000
    measured=evidence['measurement']
    result=dict(row,reason=evidence['decision']['reason'],instrument=measured['reason'],
        target_relative=(requested-public).tolist(),tip_relative=(tip[:2]*1000-public).tolist(),
        extra=info['requested_extra'])
    if 'distance' not in evidence['decision']:return result
    outcome=components(requested,tip*1000,rotation,measured['center'],public)
    check(abs(outcome['norm']-evidence['decision']['distance'])<1e-7,'Wrong station distance')
    return dict(result,**outcome)


def reduce(rows):
    check(len(rows)==len({x['slot'] for x in rows})==126 and len({x['group'] for x in rows})==3,
          'Incomplete comparison')
    result={}
    for g in t.PANEL:
        assigned=[x for x in rows if x['goal']==[g.x,g.z]]
        known=[x for x in assigned if 'norm' in x]
        check(len(assigned)==18,'Missing intent')
        def med(k):
            if not known:return None
            data=np.asarray([x[k] for x in known])
            return np.median(data if data.ndim==1 else np.linalg.norm(data,axis=1)).item()
        result[str((g.x,g.z))]=dict(n=len(assigned),entered=sum(x['entered'] for x in assigned),
             reasons=dict(Counter(x['reason'] for x in assigned)),known=len(known),tracking_mm=med('track'),
             offset_residual_mm=med('residual'),distance_mm=med('norm'),
             medians={k:np.median([x[k] for x in known],axis=0).tolist() for k in
                 ('target_relative','tip_relative','offset','track','residual','arrival')} if known else {})
    return result


def audit():
    prior=load(t.REPORT/'verification.json')
    verify(ROOT,prior['artifacts'])
    check(not prior['promotion'],'Wrong diagnostic')
    d=load(t.RESULT)
    book=t.ledger.authorize(t.CYCLE,t.previous(),use='screen')
    check(book.head==d['head'] and d['blind']==digest(t.BLIND),'No registered test')
    bundle=opening.folder('arrival')
    actor=models(bundle,device='cpu')[1]
    rows=[extract(r,book,actor) for r in d['records']]
    paths=[HERE/'arrival_decomposition.py',HERE/'motor.py',HERE/'handoff.py',ROOT/'training/revision_v21/handoff.py',
           t.AUTH,t.RESULT,t.REPORT/'verification.json',bundle/'bundle.json']
    return dict(sources=hashes(paths),rows=rows,summary=reduce(rows),training=False,post_hoc=True,
        external=False,promotion=False,live=False,confirmation=False)


if __name__=='__main__':
    report=audit()
    if sys.argv[1:]==['record']:publish(RESULT,report)
    else:check(sys.argv[1:]==['verify'] and report==load(RESULT),'Audit changed')
    print(report['summary']['(32, 13)'],report['summary']['(32, 17)'])
