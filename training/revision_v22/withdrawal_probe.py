"""Sensitivity of the actual P1 to finger measurements, prior commands and view refresh."""
import time
import sys
from collections import Counter
import numpy as np
import torch
from training.revision_v2.imitate import assemble,mini
from training.revision_v21 import executor
from . import timing_study as study,settling_practice as s,jaw_coordination as j
from .contracts import ROOT,HERE,DESIGN,check,load,digest,verify,hashes,publish

PLAN=ROOT/'plans/revision-v22-withdrawal-feedback.json'
AUTH=s.REPORT/'withdrawal-authority.json'
RESULT=s.REPORT/'withdrawal-result.json'
ARMS=('observed','fingers','previous','both','both_and_views')


def register():
    rows,_=study.approved()
    cfg=load(PLAN)
    check(cfg['design']==digest(DESIGN) and not any(cfg[k] for k in (
          'training','live','external','promotion','confirmation')) and len(rows)==56
          and not load(study.RESULT)['development'] and not RESULT.exists(),'Invalid audit')
    files=[PLAN,DESIGN,study.AUTH,study.SUPPORT,study.RESULT,s.AUTH,s.REPLAY,s.ledger.locked(s.CYCLE),
           HERE/'withdrawal_probe.py',HERE/'tests/test_withdrawal_probe.py',HERE/'release_data.py',
           HERE/'release_actor.py',ROOT/'training/revision_v2/imitate.py',
           ROOT/'training/revision_v21/actors.py']
    publish(AUTH,dict(sources=hashes(files),created=time.time_ns(),actor=load(j.AUTH)['parent'],
            external=False,training=False,live=False,promotion=False,confirmation=False))


def intervene(x,at,arm):
    check(arm in ARMS and x['q'].shape[0]==1 and 0<=at<x['q'].shape[1],'Bad intervention')
    y={k:v.clone() if k in ('q','prev','dq','idx') else v for k,v in x.items()}
    if arm in ('fingers','both','both_and_views'):
        y['q'][:,at+1:,7:]=x['q'][:,at:at+1,7:]
        y['dq'][:,at+1:,7:]=0.
    if arm in ('previous','both','both_and_views'):
        y['prev'][:,at+1:,7:]=x['prev'][:,at:at+1,7:]
    if arm=='both_and_views':
        y['idx'][:,at+1:]=x['idx'][:,at:at+1]
    return y


def predicted(models,b):
    out=[m(b) for m in models]
    cmd,events=[torch.stack([o[k] for o in out]).mean(0)[0,:,0].cpu().numpy() for k in (0,1)]
    return cmd,events


def codes(e):
    return 2-np.argmax(e[:,::-1],axis=1)


def episode(row,rec,net,models,frame):
    slot=row['slot']
    result=dict(slot=slot,parent=row['group'],n=rec['place'],onset=rec['onset'])
    if not rec['place']:return result
    f=s.STORE/slot
    check(digest(f/'seal.json')==rec['seal'],'Missing record')
    verify(f,load(f/'seal.json'))
    e=j.data.sensors(f,net,frame)
    n=len(e['targets'])
    check(n==rec['place'],'Changed prefix')
    # Dummy labels are omitted before any model call.
    e.update(mask=np.zeros((n,8),bool),chunk=np.zeros((n,8,8),np.float32),events=np.full((n,8),-100))
    x=mini(assemble([e],'cuda'),torch.tensor([0],device='cuda'),False)
    for key in ('mask','events','chunk'):del x[key]
    x['estimate']=torch.as_tensor(e['estimate'],device='cuda')[None]
    x['opened']=torch.zeros((1,n),device='cuda')
    cmd,logits=predicted(models,x)
    logged=np.fromfile(f/'learner.bin',np.float32).reshape(-1,executor.FLOATS)[:n]
    delta=float(np.max(abs(cmd-logged[:,:8])))
    check(delta<=.0001 and np.array_equal(codes(logits),codes(logged[:,64:67])),'Factual control mismatch')
    z=e['xyz'][:,2]*1000
    gap=e['q'][:,7:].sum(1)*1000
    result.update(delta=delta,final_z=float(z[-1]),min_z=float(z.min()),max_gap=float(gap.max()),
                  finish=bool(codes(logits)[-1]==1))
    at=rec['onset']
    if at is None:return result
    check(at+1<n and np.array_equal(e['prev'][at+1,7:],e['targets'][at,7:]),'Noncausal alignment')
    outcomes={}
    for arm in ARMS:
        y=intervene(x,at,arm)
        motor,evt=predicted(models,y)
        check(np.array_equal(motor[:at+1],cmd[:at+1]) and np.array_equal(evt[:at+1],logits[:at+1]),
              'Changed prefix')
        decisions=codes(evt)
        steps=np.flatnonzero(decisions[at+1:]!=0)
        first=int(steps[0]+at+1) if len(steps) else None
        outcomes[arm]=dict(first=first,finish=first is not None and int(decisions[first])==1,
              final=bool(decisions[-1]==1),mean_arm_mrad=float(np.abs(motor[at+1:,:7]-cmd[at+1:,:7]).mean()*1000))
    return dict(result,controls=outcomes)


def summary(rows):
    check(len(rows)==len({r['slot'] for r in rows})==56,'Incomplete controls')
    omitted=[r for r in rows if r['n'] and r['onset'] is None]
    entered=[r for r in rows if r['onset'] is not None]
    check(len(entered)==44 and len(omitted)==3,'Practice mismatch')
    stats={}
    for arm in ARMS:
        wins=[r for r in entered if r['controls'][arm]['finish']]
        stats[arm]=dict(finish=len(wins),parents=len({r['parent'] for r in wins}),
            final=sum(r['controls'][arm]['final'] for r in entered),
            median_change_mrad=float(np.median([r['controls'][arm]['mean_arm_mrad'] for r in entered])))
    closed=[r for r in omitted if r['max_gap']<45 and r['finish']]
    weak=bool(closed and stats['both']['finish']*2>=len(entered) and stats['both']['parents']>=3)
    return dict(controls=stats,omitted=len(omitted),closed_finish=len(closed),
                closed_parents=len({r['parent'] for r in closed}),by_parent=dict(Counter(r['parent'] for r in closed)),
                entered=len(entered),upstream=len(rows)-len(entered)-len(omitted),
                max_discrepancy=max(r['delta'] for r in rows if r['n']),motivates_physical_test=weak)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    j.cv2.setNumThreads(1)
    verify(ROOT,load(AUTH)['sources'])
    rows,mapping=study.approved()
    models,frame=j.diagnosis.load_models()
    net=j.dino()
    records=[episode(r,mapping[r['slot']],net,models,frame) for r in rows]
    stats=summary(records)
    publish(RESULT,dict(summary=stats,records=records,authority=digest(AUTH),live=False,external=False,
                        promotion=False,training=False,confirmation=False))
    print(stats)


if __name__=='__main__':{'register':register,'run':run}[sys.argv[1]]()
