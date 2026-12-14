"""A1. Lift-dependent advice is computable, the changed arrival is not."""
import time
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import ConvexHull
from training.revision_v2.contracts import ROOT, load, digest, verify, publish, check
from training.revision_v2.handoff import arrival
from training.revision_v2.replay import camera, unpack
from training.revision_v21.contracts import REPORT, OUT, HERE
from training.revision_v21 import carry_fit, opening, gate_adapter, foreground_study as fg
from training.revision_v21.journal import verify_authority

C=Path(__file__).resolve().parent
PLAN=ROOT/'plans/revision-v21-closure.json'
M=ROOT/'reports/revision-v21-closure-20261214'
N=ROOT/'outputs/revision-v21-closure-20261214'
Q=REPORT/'qualification-assignments.json'
INDEX=REPORT/'capture-inventory.json'
REG=M/'A1-register.json'
LOCK=M/'A1-predictions.json'
RESULT=M/'A1-decision.json'

def bind(path,files,**kw):
    publish(path,dict(sources={str(f.relative_to(ROOT)):digest(f) for f in files},registered_ns=time.time_ns(),**kw))

def register():
    check(not LOCK.exists() and not RESULT.exists(),'Already evaluated')
    verify_authority(opening.TEST,digest(opening.LOCK))
    bind(REG,[PLAN,Path(__file__).resolve(),Q,INDEX,opening.LOCK,opening.FIT,carry_fit.FIT,fg.CAL,fg.FIT,
        *gate_adapter.files(),HERE/'gate_adapter.py',HERE/'carry_fit.py',HERE/'carry_probe.py',
        *(ROOT/'training/revision_v2'/(n+'.py') for n in ('actors','replay','handoff','features'))],
        assessment='Archived sensor replay only',confirmation=False)

def inside(x,cloud):
    points=np.array([r['x'][1:] for r in cloud if r.get('x') is not None and r.get('error_mm') is not None])
    planes=ConvexHull(points).equations
    return dict(box=bool(((points.min(0)<=x)&(x<=points.max(0))).all()),
                hull=bool((planes[:,:2]@x+planes[:,2]<=1e-9).all()))

def predict():
    verify(ROOT,load(REG)['sources'])
    cfg=load(PLAN)
    idx=load(INDEX)['records']
    fit=load(opening.FIT)
    orig=load(carry_fit.FIT)
    assert fit['delta_mm']['arrival']==orig['delta_mm']['conditioned']
    jobs=[r for r in load(Q)['rows'] if r['role']=='actor_qualify']
    check(len(jobs)==42 and len({r['slot'] for r in jobs})==42 and
          all(sum(r['goal']==g for r in jobs)==6 for g in cfg['goals']),'Incomplete intent menu')
    rows=[]
    with gate_adapter.isolated() as gate:
        for r in jobs:
            i=r['slot']
            folder=OUT/'slots'/i
            seal=digest(folder/'seal.json')
            check(idx[i]['seal']==seal and idx[i]['role']==r['role'] and idx[i]['group']==r['group'],'Unbound exposure')
            hashes=load(folder/'seal.json')
            verify(folder,{k:hashes[k] for k in ['lift-wrist.png','arrival-wrist.png','arrival-workspace.png','motion.npz']})
            x=carry_fit.design(camera(folder/'lift-wrist.png'))
            delta={k:float(x@w) for k,w in fit['delta_mm'].items()}
            check(np.isfinite(list(delta.values())).all(),'Nonfinite adjustment')
            old=arrival(camera(folder/'arrival-wrist.png'),unpack(folder/'motion.npz')['q'][int(np.flatnonzero(
                unpack(folder/'motion.npz')['stage']==1)[-1])+1])
            new=gate_adapter.read(folder,gate)
            rows.append(dict(slot=i,seal=seal,x=x.tolist(),delta=delta,increment=delta['conditioned']-delta['arrival'],
                        allowed=abs(delta['conditioned'])<=12,original=inside(x[1:],orig['rows']),
                        opening=inside(x[1:],fit['rows']),legacy=old,H2=new))
    publish(LOCK,dict(rows=rows,registered=digest(REG),locked_ns=time.time_ns()))

def decide():
    v=load(LOCK)
    check(v['registered']==digest(REG) and v['locked_ns']>load(REG)['registered_ns'],'Lock')
    jobs={r['slot']:r for r in load(Q)['rows'] if r['role']=='actor_qualify'}
    path=REPORT/'actor_qualify.json'
    past={r['slot']:r for r in load(path)['rows']}
    rows=v['rows']
    check(set(jobs)==set(past)=={r['slot'] for r in rows} and len(rows)==42,'Enrollment')
    stats=[]
    for g in load(PLAN)['goals']:
        part=[r for r in rows if jobs[r['slot']]['goal']==g]
        wins=[r for r in part if past[r['slot']]['Y'] is True]
        d=[r['delta']['conditioned'] for r in part]
        stat=dict(goal=g,eligible=sum(r['allowed'] for r in part),
            racks=sorted({jobs[r['slot']]['layout'] for r in part if r['allowed']}),
            delta_range=[min(d),max(d)],maximum_change=max(abs(r['increment']) for r in part),
            old_wins=len(wins),would_stop_prior_win=sum(not r['allowed'] for r in wins),
            outside_box=sum(not r['opening']['box'] for r in part),
            outside_hull=sum(not r['opening']['hull'] for r in part),
            old_h2_accept=sum(r['H2']['checked'] is True for r in part),
            old_legacy_accept=sum(r['legacy'] is True for r in part))
        print(stat)
        stats.append(stat)
    usable=[s['goal'] for s in stats if len(s['racks'])==2]
    publish(RESULT,dict(locked=digest(LOCK),sensor_record=digest(path),rows=stats,
            handoff_screen=([0,13] in usable and len(usable)>1),no_placement=True,decided_ns=time.time_ns()))

if __name__=='__main__':
    import sys
    cv2.setNumThreads(1)
    {'register':register,'predict':predict,'decide':decide}[sys.argv[1]]()
