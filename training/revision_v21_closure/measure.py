"""Separated sensor calls, independent optical read and paired handoff accounting."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import random, sys, time
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import ROOT,STRIDE,check,load,publish,digest,verify
from training.revision_v2.features import dino
from training.revision_v2.sensors import images
from training.revision_v2.replay import camera,unpack
from training.revision_v2.handoff import arrival
from training.revision_v21 import (instrument,screen,opening_score,carry_score,foreground_study as fg,
    handoff_fit as ref, handoff, foreground, gate_adapter)
from training.revision_v21.contracts import HERE
from training.revision_v21.journal import consumed
from .compatibility import C,M,N,bind
from .collect import AUTH,BASE,LEDGER,PROTOCOL,window

READER=M/'A2-read-authority.json'
PRED=M/'A2-predictions.json'
FINAL=M/'A2-decision.json'
READS=N/'blinded'
ROLE='natural_and_interior'

def register():
    verify(ROOT,load(AUTH)['sources'])
    bind(READER,[AUTH,C/'measure.py',C/'switch.py',*(HERE/(k+'.py') for k in
        ('instrument','screen','opening_score','carry_score','route_actor','invocation','events'))],
        conditions='Terminal only for qualification. First H2 positive for interior diagnostic. No future view.',
        model_updates=False,confirmation=False)

def scope():
    verify(ROOT,load(READER)['sources'])
    auth=load(AUTH)
    verify(ROOT,auth['sources'])
    jobs=load(LEDGER)['rows']
    check(not auth['allow_place'] and len(jobs)==len({r['slot'] for r in jobs})==112,'Changed allocation')
    return jobs

def packet(t,extra=False):
    f=BASE/'slots'/t['id']
    check(digest(f/'seal.json')==t['seal'],'Detached packet')
    check(load(f/'seal.json')['motion.npz']==digest(f/'motion.npz'),'Changed joints')
    stem=t['sample']
    def im(s):
        name=stem+'-'+s+'.png'
        check(load(f/'seal.json')[name]==digest(f/name),'Changed frame')
        return camera(f/name)
    k=t['tick']
    q=unpack(f/'motion.npz')['q'][k-4:k+1]
    obs=im('wrist'),im('workspace'),q
    return (*obs,im('comparison')) if extra else obs

def audit(r,ctx,fit,weights):
    f=BASE/'slots'/r['slot']
    key=digest(AUTH)
    check(consumed(f,r,key),'Not closed')
    tok=dict(id=r['slot'],seal=digest(f/'seal.json'))
    info=load(f/'outcome.json')
    check(info['actor']==ctx['place'] and info['assistance']==0 and
          info['carry_bundle']==fit['bundles']['conditioned'] and info['source']=='actor','Source')
    if info['status']=='unlocalized':
        motor=f/'motor.bin'
        check(not info['ticks'] and (not motor.exists() or motor.stat().st_size==0),
              'Action after failed localization')
        return dict(**tok,status=info['status'],decisions=0,near=[]),[]
    with patch.object(instrument,'OUT',BASE):
        m,info,cmd,crops=instrument.read(r,key)
    log=screen.check_motor(f,m,info,cmd,crops,'P1')
    carry_score.motor_check(f,'conditioned',weights,fit)
    check((m['stage']<2).all() and (log['stage']<2).all() and
          'withdrawal' not in info['boundaries'] and 'settled' not in info['boundaries'],'PLACE leakage')
    end=info['boundaries'].get('arrival')
    check((end is not None)==(info['status']=='handoff_only'),'Wrong stop')
    eligible=[int(t) for t in m['frames'] if t>=4 and t%STRIDE==0 and
              m['stage'][t-1]==1 and window(m['q'][t])][:12]
    check(eligible==info.get('near',[]),'Changed window')
    decisions=[]
    for t in eligible:
        token=dict(**tok,sample='near'+str(t),tick=t)
        wr,ws,q=packet(token)
        check(np.array_equal(images(ws,wr),crops[np.searchsorted(m['frames'],t)]),'Unbound switch frame')
        decisions.append(token)
    row=dict(**tok,status=info['status'],decisions=len(log),near=eligible,arrival=end,
             correction=info.get('correction_mm'),issued=len(m['targets']))
    return row,decisions

def corrupt(obs,fault):
    w,s,q=obs
    w,s=w.copy(),s.copy()
    if fault=='blackout':
        w[:]=0
        s[:]=0
    elif fault=='occlude':
        w[270:720]=0
        s[:]=0
    elif fault=='truncate':
        w[430:]=0
    else:
        raise ValueError(fault)
    return w,s,q

@torch.inference_mode()
def details(obs,reply,net):
    # Reproduce the isolated packet's centre and axis for the original error test.
    with fg.learner():
        x=fg.tensorize([obs],net)
        z=ref.predict('multi',x)[0]
    q=obs[2][-1]
    cal=load(fg.CAL)['arms']['multi']
    raw=handoff.decision(q,z,x[2][0].cpu().numpy(),cal)
    choice=raw if raw is not True or reply['verified'] else None
    check(choice==reply['checked'] and abs(handoff.location(q,z['centre_mm'])-reply['distance'])<1.e-4 and
          abs(float(np.linalg.norm(z['sd_mm'])*cal['factor'])-reply['radius'])<1.e-4,'H2 reproduction')
    _,parts,_=foreground.crop_pair(*obs)
    return dict(**z,accepted=reply['checked'],before_projection=raw,validity=x[2][0].cpu().numpy().tolist(),
                view_status=[p.state for p in parts])

def endpoint(t,query,net):
    obs=packet(t)
    result=query(*obs)
    head=details(obs,result,net)
    for fault in ('blackout','truncate','occlude'):
        head[fault]=query(*corrupt(obs,fault))['checked']
    return dict(**t,incumbent=arrival(obs[0],obs[2][-1]),checked=head,isolated=result)

def scan(choices,query):
    # The stopping time is a function only of the prefix observed so far.
    calls=[]
    for t in choices:
        r=query(*packet(t))
        calls.append(dict(**t,isolated=r))
        if r['checked'] is True:
            break
    return calls

def predict():
    check(not PRED.exists() and not FINAL.exists() and not READS.exists(),'Closed records')
    jobs=scope()
    ctx,fit,weights,_=opening_score.verify_fit()
    random.Random(2191721).shuffle(jobs)
    check({p.name for p in (BASE/'slots').iterdir()}=={r['slot'] for r in jobs},'Missing starts')
    attempts=[]
    terminal=[]
    candidates=[]
    paths=[]
    net=dino()
    with gate_adapter.isolated() as query:
        for i,r in enumerate(jobs):
            row,choices=audit(r,ctx,fit,weights)
            attempts.append(row)
            if row.get('arrival') is not None:
                t=dict(id=row['id'],seal=row['seal'],tick=row['arrival'],sample='arrival')
                terminal.append(endpoint(t,query,net))
            calls=scan(choices,query)
            paths.append(dict(id=row['id'],calls=calls))
            # Compare only if a further command was actually issued at that reading.
            if calls and calls[-1]['isolated']['checked'] is True and calls[-1]['tick']<row['issued']:
                candidates.append(calls[-1])
            if (i+1)%8==0:print('Read',i+1,flush=True)
    publish(PRED,dict(reader=digest(READER),authority=digest(AUTH),locked_ns=time.time_ns(),attempts=attempts,
                      terminal=terminal,interior=candidates,scans=paths))
    print('Locked all handoff and switch forecasts',flush=True)

def tokens():
    p=load(PRED)
    switches=load(M/'B2-command-replay.json')
    check(switches['source']==digest(PRED) and switches['locked_ns']>=p['locked_ns'] and
          switches['dispatched']==0,'No switch replay')
    check(p['reader']==digest(READER) and p['authority']==digest(AUTH),'Lock mismatch')
    rows=[{k:t[k] for k in ('id','sample','tick','seal')}|dict(reached=True) for t in p['terminal']+p['interior']]
    random.Random(2191723).shuffle(rows)
    return rows

def measure(votes=None):
    jobs={r['slot']:r for r in scope()}
    ts=tokens()
    out=READS/ROLE
    with patch.multiple(ref,STORE=READS,cohort=lambda _:ts,packets=packet):
        if votes is None:
            ref.panels(ROLE)
            return
        check((out/'panels.json').stat().st_mtime_ns>load(M/'B2-command-replay.json')['locked_ns'],'Missing blind step')
        ref.label(ROLE,votes)
    reference=load(out/'reference.json')
    pred=load(PRED)
    keys={(r['id'],r['tick']):r for r in pred['terminal']+pred['interior']}
    check(len(keys)==len(ts),'Overlapping samples')
    rows=[]
    early=[]
    for t,b in zip(ts,reference['rows'],strict=True):
        check(all(b[k]==t[k] for k in t),'Reference drift')
        a=jobs[t['id']]
        p=keys[t['id'],t['tick']]
        r=dict(**p,group=a['group'],mode=a['mode'],layout=a['layout'],goal=a['goal'],
               held=b['held'],pose=b['pose'],valid=b['valid'],reason=b['reason'])
        (rows if r['sample']=='arrival' else early).append(r)
    rule=load(ref.PLAN)['qualification']
    stats={}
    for mode in ('free','flat2'):
        stats[mode]={}
        for rack in ('both','IO','OI'):
            x=[r for r in rows if r['mode']==mode and rack in ('both',r['layout'])]
            entries=[r for r in pred['attempts'] if jobs[r['id']]['mode']==mode and rack in ('both',jobs[r['id']]['layout'])]
            stats[mode][rack]=summary(entries,x,rule)
    publish(FINAL,dict(locked=digest(PRED),commands=digest(M/'B2-command-replay.json'),reference=digest(out/'reference.json'),votes=digest(out/'votes.json'),
            stats=stats,rows=rows,early=early,decided_ns=time.time_ns(),
            eligible=[mode for mode,d in stats.items() if d['both']['H2']['passed']],
            deployment=False,confirmation=False))
    print({m:s['both'] for m,s in stats.items()})

def summary(entries,rows,rule):
    always=ref.metrics([dict(r,incumbent=True) for r in rows],'incumbent',rule)
    legacy=ref.metrics(rows,'incumbent',rule)
    H2=ref.metrics(rows,'checked',rule)
    return dict(starts=len(entries),status=dict(Counter(r['status'] for r in entries)),
                always=always,legacy=legacy,H2=H2)

if __name__=='__main__':
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if sys.argv[1]=='reference':
        measure(sys.argv[2])
    else:
        {'register':register,'predict':predict,'panels':measure}[sys.argv[1]]()
