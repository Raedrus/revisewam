"""Independently replay the sealed motor responses and reduce the registered contrasts."""
from collections import Counter,defaultdict
import time
import sys
import cv2
import numpy as np
import torch
from training.revision_v2.replay import camera,unpack
from training.revision_v2.sensors import pickup_frame,images
from training.revision_v2.policy import models
from training.revision_v2.contracts import DEST
from training.revision_v21 import executor,opening,instrument
from training.revision_v21.journal import consumed
from . import carry_choice_live as t,clearance_replay,response_score
from .motor import CarryGoal
from .contracts import ROOT,HERE,check,load,digest,hashes,verify,publish

LOCK=t.REPORT/'readout.json'
FORECAST=t.REPORT/'forecast.json'


def register():
    t.jobs()
    check(not t.ledger.locked(t.CYCLE).exists() and not t.RESULT.exists(),'Late readout specification')
    publish(LOCK,dict(sources=hashes([t.PLAN,t.AUTH,t.SCHEDULE,HERE/'carry_choice_audit.py',
                 HERE/'tests/test_carry_choice_audit.py']),time_ns=time.time_ns(),external=False,
                 scope='Full population. Read optical estimates only after signed source closure.'))


def measure(f,m,point,tool):
    w,s=[camera(f/(point+'-'+k+'.png')) for k in ('wrist','workspace')]
    h=m['q'][tool-4:tool+1]
    check(tool>=4 and tool in m['frames'] and m['stage'][tool-1]==int(point=='arrival'),'No fresh exposure')
    return response_score.measure(w,s,h),w,s,h


def replay(r,book,client,decoder,optical,service):
    f=t.STORE/r['slot']
    check(consumed(f,r,digest(t.AUTH)) and digest(f/'seal.json')==book.sources[f.name].payload,'Seal mismatch')
    m=unpack(f/'motion.npz')
    written=clearance_replay.written(f,m)
    cmd=load(f/'command.json')
    info=load(f/'outcome.json')
    crops=unpack(f/'images.npz')['crops']
    log=np.fromfile(f/'motor.bin',executor.LOG)
    check(info['role']==r['role']=='actor_valid' and info['actor']==client.identity and
          info['source']==cmd['source']=='actor' and not info['assistance'] and not info['engineered_control']
          and info['arm']=='P1' and cmd['goal']==r['goal'] and not log['override'].any()
          and len(written)==info['ticks'] and np.isin(m['stage'],[0,1]).all()
          and np.array_equal(m['q'][0],m['initial'][-1]),'Untrusted motor execution')
    for point,j in info['boundaries'].items():
        s,w=[camera(f/(point+'-'+k+'.png')) for k in ('workspace','wrist')]
        check(j in m['frames'] and np.array_equal(images(s,w),crops[np.searchsorted(m['frames'],j)]),
              'Exposure drift')
        if point=='start':
            xyz,axis=pickup_frame(s,w,m['q'][0])
            check(j==0 and np.array_equal(xyz,cmd['local']['tab_xyz']) and
                  np.array_equal(axis,cmd['local']['tab_axis']),'Different localization')
    lift=info['boundaries'].get('lift')
    arrival=info['boundaries'].get('arrival')
    status=info['status']
    check((arrival is not None)==(status=='carry_completed') and
          (book.sources[f.name].state=='complete')==(arrival is not None),'Status mismatch')
    row={k:r[k] for k in ('slot','match','group','layout','goal','arm')}
    row.update(seal=digest(f/'seal.json'),status=status,calls=len(log),written=len(written),
         carry=int((m['stage']==1).sum()),clamps=int(((log['reason']&3)>0).sum()),
         lift=None,arrival=None,decision=None,extra=None,command=None,
         lift_ok=bool(lift is not None and executor.lift_ok(m['q'][lift])))
    client.extra=None
    row['commitment']=None
    if lift is not None:
        row['lift'],w,s,h=measure(f,m,'lift',lift)
        if row['lift_ok']:
            call=service(w,s,h)
            chosen=t.select(call,r['arm'])
            lock=load(f/'pre-carry.json')
            check(lock['tick']==lift and lock['authority']==digest(t.AUTH) and lock['call']==call
                  and lock['selected']==chosen and lock['policy']==r['arm'] and
                  load(f/'started.json')['started_ns']<lock['created']<info['finished'],'Choice drift')
            row['commitment']=digest(f/'pre-carry.json')
            row['choices']=call['proposals'].get('arms',{})
            if 'reason' in chosen:
                check(status==chosen['reason'] and not (f/'invoked.json').exists(),'Refusal bypass')
            else:
                invoked=load(f/'invoked.json')
                check(invoked['commitment']==row['commitment'] and invoked['tick']==lift and
                      lock['created']<invoked['created']<info['finished'] and
                      all(info[k]==v for k,v in chosen.items()) and
                      chosen['base_dx_mm']==t.prev.reference(w),'Missing pre-motion binding')
                client.extra=tuple(chosen['requested_extra'])
                row.update(extra=list(client.extra),total=chosen['total_dx_mm'],base=chosen['base_dx_mm'])
    if not row['lift_ok']:
        check(not (f/'pre-carry.json').exists() and not (f/'invoked.json').exists(),'Premature proposal')
    check((client.extra is not None)==bool((log['stage']==1).any()),'Unauthorized CARRY')
    stage=None
    for (p,pixel,applied),record in zip(instrument.packets(f,m,info,cmd,crops),log,strict=True):
        first=p.stage!=stage
        if first:
            check((stage,p.stage) in ((None,0),(0,1)),'Invalid stage transition')
            stage,count=p.stage,0
        raw,key=client.predict(p,pixel,'P1')
        check(key==record['sha'].tobytes().hex() and np.array_equal(raw,record['raw'])
              and stage==record['stage'],'Isolated actor mismatch')
        target,code,why,count,override=executor.guarded(p.q[-1],raw,stage,'P1',count)
        check(not override and record['reason']==why and np.array_equal(target,record['target'])
              and applied==(code!=2 and count<5) and (not applied or np.array_equal(target,written[p.tick])),
              'Guard or actuator mismatch')
        if first and stage==1:
            check(p.tick==lift,'Late intervention')
            replica,applied,_,_=t.package.port.choice.first_action(decoder,raw,p.q[-1],client.extra)
            check(np.array_equal(replica,raw[:152]) and np.array_equal(applied,target),'Selected command changed')
            _,anchor,_,_=t.package.port.choice.first_action(decoder,raw,p.q[-1],(0.,0.))
            row['command']=float(abs(target[:7]-anchor[:7]).max())
    if arrival is not None:
        row['arrival'],w,s,h=measure(f,m,'arrival',arrival)
        result=optical('arrival',w,s,h)
        row['decision']=result['decision']
        if 'relative' in row['arrival']:
            check(np.array_equal(result['measurement']['parameters'][:6],row['arrival']['relative']),
                  'Optical reconstruction drift')
            if 'relative' in row['lift']:
                row['slip_mm']=float(np.linalg.norm(np.subtract(row['arrival']['relative'][:3],row['lift']['relative'][:3])))
    return row


def admitted(row):
    return row['decision'] is not None and row['decision']['admit'] is True


def cell(rows):
    known=[r for r in rows if r['arrival'] and 'tab' in r['arrival']]
    def med(v):return float(np.median(v)) if v else None
    return dict(n=len(rows),lift=sum(r['lift_ok'] for r in rows),completed=sum(r['arrival'] is not None for r in rows),
        measured=len(known),admitted=sum(map(admitted,rows)),
        reasons=dict(Counter(r['decision']['reason'] if r['decision'] else r['status'] for r in rows)),
        abs_x_mm=med([abs(r['arrival']['tab'][0]-340.) for r in known]),
        abs_pitch_deg=med([abs(r['arrival']['tab'][1]) for r in known]),
        x_request=med([r['extra'][0] for r in rows if r['extra'] is not None]),
        pitch_request=med([r['extra'][1] for r in rows if r['extra'] is not None]),
        distance=med([r['decision']['distance'] for r in known if 'distance' in r['decision']]),
        changed=sum(r['command'] is not None and r['command']>1.e-6 for r in rows))


def summarize(records):
    groups=defaultdict(dict)
    for r in records:
        check(r['arm'] not in groups[r['match']],'Duplicate arm')
        groups[r['match']][r['arm']]=r
    check(len(groups)==24 and all(set(d)==set(t.ARMS) and
          len({(r['group'],r['layout'],tuple(r['goal'])) for r in d.values()})==1 for d in groups.values()),
          'Incomplete matches')
    population=Counter((r['group'],r['layout'],r['goal'][1],r['arm']) for r in records)
    parents={r['group'] for r in records}
    check(len(parents)==6 and population==Counter((g,l,z,a) for g in parents for l in ('IO','OI')
          for z in (13,17) for a in t.ARMS),'Wrong parent grid')
    def wins(a,z):
        return {k for k,d in groups.items() if d[a]['goal']==[32,z] and admitted(d[a])}
    contrasts={}
    verdicts={}
    for arm in ('both','prior_same_support'):
        comparisons={}
        for baseline in t.ARMS:
            if arm==baseline:continue
            comparisons[baseline]={str(z):dict(gains=sorted(wins(arm,z)-wins(baseline,z)),
                losses=sorted(wins(baseline,z)-wins(arm,z))) for z in (13,17)}
        contrasts[arm]=comparisons
        gains=[groups[k][arm] for k in comparisons['previous']['13']['gains']]
        verdicts[arm]=dict(beats_controls=all(len(wins(arm,13))>len(wins(k,13))
                  for k in ('previous','x','constant','anchor')),both_racks=len({r['layout'] for r in gains})==2,
                  three_parents=len({r['group'] for r in gains})>=3,high=len(wins(arm,17))>=len(wins('previous',17)))
    eligible={k:all(v.values()) for k,v in verdicts.items()}
    fit_effect=(eligible['both'] and len(wins('both',13))>len(wins('prior_same_support',13))
                and len(wins('both',17))>=len(wins('prior_same_support',17)))
    cells={str(z):{a:cell([r for r in records if r['goal']==[32,z] and r['arm']==a])
                for a in t.ARMS} for z in (13,17)}
    rack={l:{str(z):{a:sum(r['layout']==l and r['goal']==[32,z] and r['arm']==a and admitted(r)
                for r in records) for a in t.ARMS} for z in (13,17)} for l in ('IO','OI')}
    shared=[r['choices'] for r in records if r.get('choices') and
            all('extra' in r['choices'][a] for a in ('prior_same_support','both'))]
    return dict(arms=cells,racks=rack,paired=contrasts,checks=verdicts,screen=eligible,fit_effect=fit_effect,
            commitments=sum(r['commitment'] is not None for r in records),same_input=len(shared),
            identical=sum(p['both']['extra']==p['prior_same_support']['extra'] for p in shared),
            totals=cell(records),max_abs_total=max((abs(r['total']) for r in records if r['extra']),default=None),
            **{k:sum(r[k] for r in records) for k in ('calls','written','carry','clamps')})


def predict():
    verify(ROOT,load(LOCK)['sources'])
    book=t.ledger.authorize(t.CYCLE,t.previous(),use='screen')
    params=t.package.port.frozen()
    cv2.setNumThreads(1)
    locked={}
    for slot,src in book.sources.items():
        f=t.STORE/slot
        check(digest(f/'seal.json')==src.payload,'Changed source')
        verify(f,load(f/'seal.json'))
        locked[slot]=None
        if not (f/'invoked.json').exists():continue
        lock=load(f/'pre-carry.json')
        tick=lock['tick']
        h=unpack(f/'motion.npz')['q'][tick-4:tick+1].copy()
        w,s=camera(f/'lift-wrist.png'),camera(f/'lift-workspace.png')
        optical=t.package.port.worker.estimate(w,s,h)
        if 'parameters' not in optical:continue
        x,z=t.package.port.choice.identified.optical_features(w,optical,params['prior']['endpoint'])
        u=lock['selected']['requested_extra']
        design=np.r_[1.,z,u]
        locked[slot]={k:(x+design@np.asarray(a['coefficient'])[:,:2]).tolist() for k,a in params.items()}
    return dict(head=book.head,calls=locked,authority=digest(t.AUTH),external=False)


def residuals(rows,forecast):
    check(len(rows)==len(forecast) and {r['slot'] for r in rows}==set(forecast),'Incomplete predictions')
    pairs=[]
    for r in rows:
        item=forecast[r['slot']]
        if item and r['arrival'] and 'tab' in r['arrival']:
            y=np.subtract(r['arrival']['tab'],[1000.*DEST[0],0.])
            pairs.append(dict(slot=r['slot'],arm=r['arm'],goal=r['goal'],
                prior=np.subtract(item['prior'],y).tolist(),candidate=np.subtract(item['candidate'],y).tolist()))
    def errors(part):
        return dict(n=len(part),**{k:np.abs([r[k] for r in part]).mean(0).tolist() if part else None
                         for k in ('prior','candidate')})
    return dict(pairs=pairs,overall=errors(pairs),by_arm={k:errors([r for r in pairs if r['arm']==k]) for k in t.ARMS})


def audit():
    verify(ROOT,load(LOCK)['sources'])
    rows=t.jobs()
    book=t.ledger.authorize(t.CYCLE,t.previous(),use='screen')
    check(load(LOCK)['time_ns']<max(s.finished for s in book.sources.values()),'Readout registered too late')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    decoder=CarryGoal(models(opening.folder('arrival'))[1])
    led=load(FORECAST)
    check(led['head']==book.head and led['authority']==digest(t.AUTH),'Forecast not bound')
    records=[]
    with t.prev.response.client() as actor,t.prev.roll.instruments.isolated(
            calibration=load(t.prev.roll.calibrate.RESULT)['radius']) as optical,t.package.isolated() as service:
        check(actor.identity==load(t.AUTH)['actor'],'Different policy')
        for r in rows:
            records.append(replay(r,book,actor,decoder,optical,service))
            print('VERIFIED',len(records),flush=True)
    return dict(records=records,summary=summarize(records),authority=digest(t.AUTH),readout=digest(LOCK),
                forecast=digest(FORECAST),residual=residuals(records,led['calls']),
                head=book.head,training=False,external=False,promotion=False,confirmation=False,routing=False)


if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    elif sys.argv[1:]==['predict']:
        check(not t.RESULT.exists(),'Readout already exposed')
        publish(FORECAST,predict())
    elif sys.argv[1:]==['audit']:publish(t.RESULT,audit())
    elif sys.argv[1:]==['verify']:check(predict()==load(FORECAST) and audit()==load(t.RESULT),'Independent decoder mismatch')
    else:raise ValueError('Unknown operation')
