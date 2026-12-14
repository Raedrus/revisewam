"""Blind prefix readback. No seating evaluator, caller output or private simulator state."""
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import random,time,sys
import numpy as np
import torch,cv2
from training.revision_v2.contracts import ROOT,digest,verify,load,check,publish,DEST
from training.revision_v2.replay import camera,unpack
from training.revision_v2.actors import point_design
from training.revision_v2.features import wrist_points
from training.revision_v2.handoff import arrival
from training.revision_v21 import opening,opening_score,instrument,screen,contrast_analysis,carry_fit,handoff_fit as ref
from .common import validated,AUTH,D,R,O,HERE,parents,bind
from .kernel import residual,admitted
from .fit import MODEL,RESULT,RULE,from_folder,isolated_reader
from .execute import BASE,LEDGER,REG
from . import optics

ENVELOPE=R/'score-authority.json'
MOTOR=R/'motor-locked.json'
READS=O/'manual'
ROLE='repair_validity'
VERDICT=R/'references.json'

def register():
    validated(REG)
    validated(optics.RULE)
    check(not MOTOR.exists() and not optics.PRED.exists(),'Late protocol')
    bind(ENVELOPE,[REG,RULE,RESULT,MODEL,optics.RULE,optics.FIT,optics.PLAN,D/'readback.py',D/'analysis.py',
          HERE/'hold_reference.py',HERE/'handoff_fit.py',HERE/'contrast_analysis.py',HERE/'gate_adapter.py'],
         scores='Post-lock independent optical reference only')

def scope():
    for f in (AUTH,RULE,REG,optics.RULE,ENVELOPE):
        validated(f)
    ctx=parents()
    jobs=load(LEDGER)['rows']
    check(len(jobs)==len({j['slot'] for j in jobs})==168 and
        all(j['role']=='repair_comparison' for j in jobs),'Cost')
    return jobs,ctx

def proposals(model,x,fit,prior):
    # Extra controls are replay-only. The same x is used for every proposal.
    c={k:float(x@prior[k]) for k in ('arrival','conditioned','constant')}
    c['local']=c['arrival']+residual(model,x[1:])
    c['same_mean']=c['arrival']+sum(fit['summary'][k]['mean'] for k in model)
    c['same_ridge']=c['arrival']+sum(float(x@fit['summary'][k]['ridge']) for k in model)
    return c

def check_start(r,reader,base,weights,model,fit,ctx):
    i=r['slot']
    f=BASE/'slots'/i
    m,info,cmd,crops=instrument.read(r,digest(REG))
    log=screen.check_motor(f,m,info,cmd,crops,'P1')
    variant=r['variant']
    name='arrival' if variant=='local' else variant
    check(info['carry_bundle']==base['bundles'][name] and info['actor']==ctx['place'] and
          info['adapter']==(digest(MODEL) if variant=='local' else None) and not info['engineered_control']
          and not log['override'].any() and not np.any(m['stage']==3),'Wrong actor')
    d=from_folder(f,BASE,m,info,reader)
    d.update(id=i,matched=contrast_analysis.verify_match(r,m['q'][0]),decisions=len(log),
        issued=len(m['targets']),approvals=info.get('arrived'),reached='arrival' in info['boundaries'])
    if 'lift' not in info['boundaries']:
        check(not (log['stage']==1).any(),'Carry before lift')
        return d
    raw=camera(f/'lift-wrist.png')
    x=carry_fit.design(raw)
    d.update(lift=digest(f/'lift-wrist.png'),query=x[1:].tolist(),shifts=proposals(model,x,fit,base['delta_mm']))
    total=d['shifts'][variant]
    check(abs(total-info['correction_mm'])<1.e-6 and admitted(total)==(d['status']!='abstain'),'Guard change')
    carry=log[log['stage']==1]
    if len(carry):
        check(admitted(total),'Dispatch after refusal')
        expected=torch.tensor(DEST[:2])+point_design(torch.tensor(wrist_points(raw)))@weights[name]
        if variant=='local':
            expected[0]+=residual(model,x[1:])*.001
        actual=carry['raw'][:,150:152]*[.08,.09]+[.42,0.]
        check(np.max(np.abs(actual-expected.numpy()))<2.e-6,'Endpoint drift')
    else:
        check(info['status'] in ('lift_failed','abstain'),'Missing carry')
    if d['reached']:
        t=info['boundaries']['arrival']
        w=camera(f/'arrival-wrist.png')
        check(arrival(w,m['q'][t])==d['approvals'],'Legacy entry changed')
    check(not (m['stage']==2).any() or d['approvals'] is True,'Unapproved PLACE prefix')
    return d

def lock():
    jobs,ctx=scope()
    check(not MOTOR.exists() and not VERDICT.exists() and not READS.exists(),'Late lock')
    check({f.name for f in (BASE/'slots').iterdir()}=={r['slot'] for r in jobs},'Extra or missing start')
    _,base,weights,_=opening_score.verify_fit()
    model=load(MODEL)
    fit=load(RESULT)
    rows=[]
    random.Random(2192783).shuffle(jobs)
    with patch.object(instrument,'OUT',BASE),patch.object(contrast_analysis,'OUT',BASE),isolated_reader() as reader:
        for j in jobs:
            rows.append(check_start(j,reader,base,weights,model,fit,ctx))
            if len(rows)%12==0:print('Reconstructed',len(rows),flush=True)
    publish(MOTOR,dict(authority=digest(ENVELOPE),rows=rows,locked_ns=time.time_ns()))

def tokens():
    jobs,_=scope()
    motor=load(MOTOR)
    optical=load(optics.PRED)
    check(motor['authority']==digest(ENVELOPE) and optical['rule']==digest(optics.RULE) and
          optical['calibration']==digest(optics.FIT) and
          {r['id'] for r in optical['rows']}=={r['slot'] for r in jobs if r['variant']=='arrival'},'Wrong role')
    checks={r['id']:r for r in motor['rows']}
    check(all(checks[r['id']]['seal']==r['seal'] for r in optical['rows']),'Changed camera seal')
    ts=[dict(id=r['id'],seal=r['seal'],reached=True) for r in motor['rows'] if r['reached']]
    random.Random(2192784).shuffle(ts)
    return ts

def packet(t,extra=False):
    f=BASE/'slots'/t['id']
    check(t['seal']==digest(f/'seal.json'),'Wrong reference')
    obs=optics.packet(f)
    if not extra:return obs
    name='arrival-comparison.png'
    check(load(f/'seal.json')[name]==digest(f/name),'Unbound reference')
    return (*obs,camera(f/name))

def panels(votes=None):
    ts=tokens()
    folder=READS/ROLE
    with patch.multiple(ref,STORE=READS,cohort=lambda _:ts,packets=packet):
        if votes is None:
            ref.panels(ROLE)
            return
        check((folder/'panels.json').stat().st_mtime_ns>max(load(x)['locked_ns'] for x in (MOTOR,optics.PRED)),
              'Reading before prediction lock')
        ref.label(ROLE,votes)
    raw=load(folder/'reference.json')
    check(all(a['seal']==b['seal'] and a['id']==b['id'] for a,b in zip(ts,raw['rows'],strict=True)),'Vote order')
    publish(VERDICT,dict(rows=raw['rows'],motor=digest(MOTOR),optics=digest(optics.PRED),
                        original=digest(folder/'reference.json'),closed_ns=time.time_ns()))

if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='reference':panels(sys.argv[2])
    else:{'register':register,'lock':lock,'panels':panels}[sys.argv[1]]()
