"""Assessment reads locked sensor predictions before opening an independent optical path."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import sys
import time
import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from training.revision_v2.features import dino
from training.revision_v2.sensors import tip_pose, TOP_DOWN
from training.revision_v21 import foreground_study as fg, gate_adapter, handoff, executor
from training.revision_v21.journal import consumed
from training.revision_v21_closure.measure import corrupt,details
from .contracts import (ROOT,HERE,REPORT,OUT,check,load,verify,digest,publish,publish_once,
                        serial)
from . import entry,calibrate,instruments
from .reference import optical
from .practice import sample
from .response_score import angle

PRED=REPORT/'entry-predictions.json'
REF=REPORT/'entry-optical-reference.json'
RESULT=REPORT/'entry-verdict.json'
ARCHIVE=OUT/'entry-predictions'
RULE=ROOT/'plans/revision-v21-handoff.json'
MATCH=ROOT/'plans/revision-v2-development.json'
FAULTS=('blackout','truncate','occlude')


def audit_sources():
    return [MATCH,HERE/'entry_audit.py',HERE/'response_score.py',ROOT/'training/revision_v21_closure/measure.py',
            ROOT/'training/revision_v21/gate_adapter.py',ROOT/'training/revision_v21/handoff_fit.py',
            ROOT/'training/revision_v21/foreground_study.py',*gate_adapter.files(),fg.FIT,fg.CAL,RULE,
            *(fg.BUNDLE/name for name in load(fg.FIT)['models'])]


def motor_check(f,r,authority):
    check(consumed(f,r,authority),'No sealed charge')
    out=load(f/'outcome.json')
    a=load(entry.AUTH)['actors']
    expected=a['conditioned' if r['arm']=='previous' else 'arrival']
    check(out['actor']==expected and out['source']=='actor' and not out['assistance']
          and out['goal_shift']==r['shift_mm'] and load(f/'command.json')['goal']==r['goal'],
          'Wrong motor authority')
    with np.load(f/'motion.npz',allow_pickle=False) as m:
        targets=m['targets']
        q=m['q']
        stages=m['stage']
        log=np.fromfile(f/'motor.bin',executor.LOG)
        check(np.array_equal(targets,np.asarray(load(f/'readback.json'),np.float32).reshape(-1,9))
              and len(q)==len(targets)+1 and np.isin(stages,[0,1]).all() and
              len(log) in (len(targets),len(targets)+1) and not log['override'].any(),
              'Actuator record mismatch')
        count=0
        for t,rec in enumerate(log):
            stage=int(rec['stage'])
            if t and stage!=log['stage'][t-1]:
                count=0
            u,code,reason,count,override=executor.guarded(q[t],rec['raw'],stage,'P1',count)
            check(not override and np.array_equal(u,rec['target']) and reason==rec['reason'] and
                  (t==len(targets))==(code==2 or count>=5),'Changed actuation')
            if t<len(targets):
                check(stage==stages[t] and np.array_equal(u,targets[t]),'Actuator disagreement')
        start=load(f/'command.json')['local']
        tick=out['boundaries'].get('lift')
        return dict(n=len(targets),status=out['status'],lift=tick is not None and executor.lift_ok(q[tick]),
                    reset=dict(**start,joints=q[0].tolist()),
                    reached='arrival' in out['boundaries'],correction=out.get('total_dx_mm'),
                    clamps=int(((log['reason']&3)>0).sum()))


def candidate_record(row,partial,original,net):
    f=entry.STORE/row['slot']
    proof=motor_check(f,row,digest(entry.AUTH))
    base=dict(slot=f.name,motion=proof,seal=digest(f/'seal.json'))
    obs=sample(f,'arrival')
    if obs is None:return base
    # Both responses are functions of the exact same native RGB/encoder tuple.
    pred=partial('arrival',*obs)
    baseline=original(*obs)
    refit=details(obs,baseline,net)
    sensors=dict(partial=dict(admit=pred['decision']['admit'],center=pred['measurement'].get('center'),
                            reason=pred['decision']['reason'],visibility=pred['measurement']['visibility']),
                 H2=dict(admit=baseline['checked'],center=refit['centre_mm']))
    for name in FAULTS:
        packet=corrupt(obs,name)
        sensors['partial'][name]=partial('arrival',*packet)['decision']['admit']
        sensors['H2'][name]=original(*packet)['checked']
    return dict(base,packet=baseline['packet'],sensors=sensors)


def predict(follow=False):
    jobs=entry.verified()
    check(not PRED.exists() and not REF.exists(),'Assessment already locked')
    cal=load(calibrate.RESULT)['radius']
    net=dino()
    with instruments.isolated(calibration=cal) as projection,gate_adapter.isolated() as baseline:
        while True:
            ready=[]
            for row in jobs:
                f=entry.STORE/row['slot']
                dest=ARCHIVE/(row['slot']+'.json')
                if not (f/'seal.json').exists():continue
                if not dest.exists():
                    value=candidate_record(row,projection,baseline,net)
                    publish(dest,value)
                item=load(dest)
                check(item['slot']==row['slot'] and item['seal']==digest(f/'seal.json'),'Stale prediction')
                ready.append(item)
            if len(ready)==len(jobs):
                publish(PRED,dict(authority=digest(entry.AUTH),rows=ready,ns=time.time_ns()))
                print('Locked',len(ready),'paired arrival calls')
                return
            if not follow:
                print('Complete',len(ready))
                return
            time.sleep(15)


def measure(obs):
    w,s,c,h=obs
    ref=optical(s,w,c,h[-1])
    if 'centre_mm' not in ref:
        return dict(valid=None,reason=ref['reason'])
    centre=np.array(ref['centre_mm'])
    axis=np.array(ref['axis'])
    toward=float(-centre@axis)
    # Require visible geometric overlap with the gripping site. Out-of-shape
    # hypotheses are unresolved, never manufactured as invalid references.
    if not abs(toward)<45 or abs(centre[1])>12.:
        return dict(valid=None,reason='grip_site_unresolved')
    tip,R,_=tip_pose(h[-1])
    axes=R@TOP_DOWN
    xyz=tip*1000+axes@centre
    dist=handoff.location(h[-1],centre)
    return dict(valid=handoff.gate(h[-1],dist),distance=dist,center=centre.tolist(),
                x_mm=float(xyz[0]-340.),pitch_deg=angle(axes@axis),kind=ref['kind'],
                sensitivity=ref['sensitivity_mm'])


def reference():
    rows=entry.verified()
    preds=load(PRED)
    check(preds['authority']==digest(entry.AUTH) and not REF.exists(),'No paired lock')
    out=[]
    for r,p in zip(rows,preds['rows'],strict=True):
        f=entry.STORE/r['slot']
        check(p['slot']==r['slot'] and digest(f/'seal.json')==p['seal'],'Changed sensors')
        result=dict(valid=None,reason='no_arrival')
        if p['motion']['reached']:
            obs=sample(f,'arrival',True)
            check(digest(gate_adapter.payload(*obs[:2],obs[-1]))==p['packet'],'RGB drift')
            result=measure(obs)
        out.append(dict(slot=f.name,**result))
    publish(REF,dict(lock=digest(PRED),rows=out,ns=time.time_ns()))


def summarize(rows,sensor,rule):
    reached=[r for r in rows if r['motion']['reached']]
    known=[r for r in reached if r['reference']['valid'] is not None]
    valid=[r for r in known if r['reference']['valid']]
    admit=lambda r:r['sensors'][sensor]['admit'] is True
    n=sum(admit(r) for r in reached)
    invalid=sum(admit(r) for r in known if not r['reference']['valid'])
    unresolved=sum(admit(r) for r in reached if r['reference']['valid'] is None)
    measured=sum(admit(r) for r in valid)
    errors=[np.linalg.norm(np.subtract(r['sensors'][sensor]['center'],r['reference']['center']))
            for r in known if r['sensors'][sensor]['center'] is not None]
    median=float(np.median(errors)) if errors else None
    corruptions={k:sum(r['sensors'][sensor][k] is True for r in reached) for k in FAULTS}
    groups=len({r['group'] for r in known})
    lifted=sum(r['motion']['lift'] for r in rows)
    missing=[]
    for test,name in (
        (len(known)>=rule['min_reference_per_family'] and groups>=rule['min_draws_per_family'],'coverage'),
        (len(known)-len(valid)>=rule['min_known_invalid'],'natural_invalids'),
        (invalid==0 and unresolved==0,'false_or_unresolved_admission'),
        (len(valid)>0 and measured>=rule['min_coverage_given_reference']*len(valid),'valid_coverage'),
        (median is not None and median<=rule['max_center_median_mm'],'pose_accuracy'),
        (len(reached)>0 and corruptions['blackout']<=len(reached)*(1-rule['min_blackout_reject']),'blackouts'),
        (lifted>0 and n>=.75*lifted,'motor_admission')):
        if not test:missing.append(name)
    return dict(n=len(rows),lifted=lifted,reached=len(reached),valid=len(valid),
                invalid=len(known)-len(valid),unknown=len(reached)-len(known),groups=groups,
                admitted=n,valid_admitted=measured,invalid_admitted=invalid,unknown_admitted=unresolved,
                median_3d_disagreement_mm=median,corrupt_admitted=corruptions,unmet=missing,
                eligible=not missing,status=dict(Counter(r['motion']['status'] for r in rows)))


def compatible(a,b,threshold):
    xy=1000*np.linalg.norm(np.subtract(a['tab_xyz'][:2],b['tab_xyz'][:2]))
    axis=np.degrees(np.arccos(np.clip(np.dot(a['tab_axis'],b['tab_axis']),-1,1)))
    q=max(abs(np.subtract(a['joints'],b['joints'])))
    return bool(xy<=threshold['max_sensed_xy_delta_mm'] and axis<=threshold['max_sensed_axis_delta_deg']
                and q<=threshold['max_joint_delta'])


def compare(rows,first,second):
    def lookup(arm):
        return {r['match']:r for r in rows if r['arm']==arm}
    left,right=lookup(first),lookup(second)
    check(left.keys()==right.keys() and len(left)>0,'Unpaired comparison')
    limits=load(MATCH)['matching']
    agreed={k for k,l in left.items() if compatible(l['motion']['reset'],right[k]['motion']['reset'],limits)}
    common=[(l,right[k]) for k,l in left.items() if k in agreed and 'center' in l['reference'] and
            'center' in right[k]['reference']]
    def errors(name):
        if not common:return None
        return np.mean([[abs(r['reference'][name]) for r in pair] for pair in common],axis=0).tolist()
    def valid(r,name):
        return r['reference']['valid'] is True and r['sensors'][name]['admit'] is True
    cells=Counter((valid(l,'partial'),valid(right[k],'H2' if second=='anchor' else 'partial'))
                  for k,l in left.items())
    return dict(arms=[first,second],pairs=len(left),compatible=len(agreed),measured=len(common),
                groups=len({a['group'] for a,b in common}),x=errors('x_mm'),pitch=errors('pitch_deg'),
                gains=cells[True,False],losses=cells[False,True])


def score():
    plan=load(entry.PLAN)
    rules=load(RULE)['qualification']
    checks=load(REF)
    preds=load(PRED)
    check(checks['lock']==digest(PRED) and preds['authority']==digest(entry.AUTH),'Unpaired roles')
    records=[]
    for r,p,z in zip(entry.verified(),preds['rows'],checks['rows'],strict=True):
        check(r['slot']==p['slot']==z['slot'],'Pair alignment')
        records.append(dict(r,**{k:v for k,v in p.items() if k!='slot'},reference=z))
    totals={}
    for mode in ('free','flat2'):
        normal=[v for v in records if v['mode']==mode and v['role']=='natural']
        induced=[v for v in records if v['mode']==mode and v['role']=='induced']
        by_arm={}
        for arm in plan['arms']:
            current=[r for r in normal if r['arm']==arm]
            by_arm[arm]={}
            for region in ('both','IO','OI'):
                cohort=[r for r in current if region=='both' or r['layout']==region]
                by_arm[arm][region]={k:summarize(cohort,k,rules) for k in ('H2','partial')}
        stress={}
        for instrument in ('H2','partial'):
            known=[r for r in induced if r['reference']['valid'] is False]
            accepted=sum(r['sensors'][instrument]['admit'] is True for r in known)
            unknown=sum(r['reference']['valid'] is None and r['motion']['reached'] and
                        r['sensors'][instrument]['admit'] is True for r in induced)
            stress[instrument]=dict(n=len(induced),known_invalid=len(known),invalid_accepts=accepted,
                                    unknown_accepts=unknown,informative=len(known)>=8 and not accepted and not unknown)
        pairs={}
        for tag in ('both','IO','OI','center'):
            sub=[r for r in normal if tag=='both' or r['layout']==tag or (tag=='center' and r['goal']==[0,13])]
            pairs[tag]={arm:compare(sub,'both',arm) for arm in ('x','anchor','previous','constant')}
        totals[mode]=dict(normal=by_arm,stress=stress,pairs=pairs)
    passed=True
    for mode,t in totals.items():
        hand=t['normal']['both']['both']['partial']['eligible'] and t['stress']['partial']['informative']
        direction=all(c['groups']>=2 and c['pitch'][0]<c['pitch'][1]
                      for rack in ('IO','OI') for c in (t['pairs'][rack]['x'],t['pairs'][rack]['anchor']))
        anchor=t['pairs']['both']['anchor']
        x=anchor['x'] is not None and anchor['x'][0]<=anchor['x'][1]
        preserved=t['pairs']['both' if mode=='free' else 'center']['anchor']['losses']==0
        t['checks']=dict(handoff=hand,improved_pitch=direction,retained_x=x,protected=preserved)
        passed=passed and all(t['checks'].values())
    publish(RESULT,dict(assigned=len(records),verification=digest(REF),stats=totals,
                        eligible_for_motor_qualification=bool(passed),deployment=False,
                        terminal_equivalent=False,confirmation=False))
    print('Eligible for separate motor qualification',bool(passed))


if __name__=='__main__':
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    {'predict':predict,'follow':lambda:predict(True),'reference':reference,'score':score}[sys.argv[1]]()
