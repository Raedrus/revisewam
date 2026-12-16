"""Read-only M2 verification. No live execution, fitting, privileged scores or promotion."""
import argparse
import contextlib
import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,read,check,digest,verify
from training.revision_v22 import continuation as p,continuation_fit as fit,continuation_film as film
from training.revision_v22.contracts import digest as sha,serial
from training.revision_v22 import continuation_tables as tables

R=p.REPORT


def roster(full):
    auth=read(p.AUTH)
    verify(ROOT,auth['sources'],full)
    rows=read(p.SCHEDULE)['rows']
    slots={r['slot']:r for r in rows}
    cert=read(p.ledger.signed(p.CYCLE))
    prior=p.previous()
    book=p.ledger.open_book(p.CYCLE,prior)
    check(112==len(rows)==len(slots) and set(slots)==set(book.slots)
          and cert['plan']==digest(p.PLAN) and cert['rows']==sha(serial(rows))
          and cert['bundle']==auth['bundle'] and cert['created']<=auth['time_ns']
          and auth['assisted'] and auth['role']=='actor_rollin_fit'
          and not any(auth[k] for k in ('training','external','live_selection','promotion','confirmation')),
          'Invalid scope')
    check(len(book.parents)==4,'Reset parent count')
    for g in book.parents:
        observed=Counter((r['layout'],tuple(r['goal']),r['condition']) for r in rows if r['group']==g)
        expected=Counter((rack,(goal.x,goal.z),c) for rack in ('IO','OI') for goal in p.PANEL for c in p.CONDITIONS)
        check(observed==expected,'Missing contrast')
    for k,r in slots.items():
        a=book.slots[k]
        pair=sha(serial([p.CYCLE,r['group'],r['layout'],r['goal']]))
        check(r['pair']==pair and k==sha(serial([pair,r['condition']])) and
              r['role']==a.role==auth['role'] and a.parent==r['group'] and
              a.preparation==sha(serial(r['jitter'])) and a.lane=='actor' and
              a.cycle==p.CYCLE and a.bundle==auth['bundle'],'Changed preparation')
    if full:check(rows==p.jobs(),'Schedule drift')
    return slots,prior,book


def status():
    slots,_,book=roster(False)
    for path in sorted((p.OUT/'signed-sources'/p.CYCLE).glob('*.json')):
        p.ledger.ingest(book,read(path))
    return dict(assigned=len(slots),signed=len(book.sources),closed=p.ledger.locked(p.CYCLE).exists(),
                replayed=p.RESULT.exists(),fit_complete=fit.RESULT.exists(),live_permission=False)


def raw(row,r,call):
    f=p.STORE/r['slot']
    check(digest(f/'seal.json')==r['seal'],'Altered seal')
    verify(f,read(f/'seal.json'),True)
    info=read(f/'outcome.json')
    m=p.unpack(f/'motion.npz')
    u=p.prefix.written(f,m)
    n=len(u)-r['hold']
    log=np.fromfile(f/'motor.bin',p.executor.LOG)
    check(r['written']==len(u) and r['calls']==len(log) in (n,n+1) and
          np.array_equal(log['target'][:n],u[:n]) and np.array_equal(log['stage'][:n],m['stage'][:n])
          and not log['override'].any() and r['status']==info['status']
          and r['transition']==info['transition'] and r['learned']==info['learned_calls']
          and r['teaching']==info['assistance'] and r['condition']==info['condition']
          and info['source']=='learner_then_teacher' and info['engineered_control']
          and read(f/'command.json')['goal']==row['goal'],'Unaccounted action')
    for stage,key in enumerate(('grasp','carry','place','hold')):
        check(r[key]==int((m['stage']==stage).sum()),'Stage mismatch')
    if r['hold']:
        check((u[-45:]==u[-46]).all(),'Different settlement action')
        rgb=np.stack([p.camera(f/(t+'-'+view+'.png')) for t in ('start','settled')
                      for view in ('comparison','workspace')])
        check(sha(rgb.tobytes())==call['packet'],'Changed reviewer frame')
    t=r['transition']
    if t is not None:
        labels=np.fromfile(f/'supervision.bin',p.SUPERVISION)
        check(t>=1 and len(log)==t+len(labels) and (log['stage'][t:]==2).all(),'Shifted handover')
        packet=(f/'trigger.bin').read_bytes()
        check(len(packet)==32+4*p.executor.FLOATS,'Lost original proposal')
        # Recover the exact first continuing full proposal from the learned calls.
        count=0
        for i in range(r['grasp']+r['carry'],t+1):
            vector=log[i]['raw'] if i<t else np.frombuffer(packet[32:],np.float32)
            target,event,_,count,override=p.executor.guarded(m['q'][i],vector,2,'P1',count)
            asks=event==0 and count<5 and target[7:].sum(dtype=np.float64)>=.045
            check(not override and asks==(i==t),'Late or ineligible trigger')
        instructor=p.Continuation()
        for j,label in enumerate(labels):
            i=t+j
            action=instructor.step(m['q'][i],u[i-1])
            expected=action.action if action.action is not None else np.zeros(9,np.float32)
            check(label['tick']==i and action.event==label['event'] and
                  action.phase==label['phase'].decode() and label['motion']==(action.action is not None)
                  and np.array_equal(expected,label['desired']),'Target or veto changed')
            if action.action is not None:
                finger=.002 if j<p.CONDITIONS[r['condition']] else .04
                check(np.array_equal(log[i]['raw'][:7],expected[:7]-m['q'][i,:7])
                      and log[i]['raw'][7]==np.float32(finger),'Wrong intervention')
    base={k:r[k] for k in ('slot','seal','calls','written','status','grasp','carry','place','hold','invoked')}
    check(p.characterize(row,base,call)==r,'Sensor reduction changed')


def practice(full):
    slots,prior,_=roster(full)
    book=p.ledger.authorize(p.CYCLE,prior)
    data=read(p.RESULT)
    blind=read(p.BLIND)
    records=data['records']
    check(data['head']==book.head==blind['head'] and data['blind']==digest(p.BLIND)
          and data['authority']==blind['authority']==digest(p.AUTH)
          and set(slots)==set(blind['calls'])=={r['slot'] for r in records} and
          data['summary']==p.summary(records) and data['assisted'] and not blind['external']
          and data['role']=='actor_rollin_fit' and not any(data[k] for k in
             ('external','promotion','confirmation','training','task_credit')),'Wrong proof')
    check(read(p.AUTH)['time_ns']<=min(x.begun for x in book.sources.values())
          and max(x.finished for x in book.sources.values())<blind['created'],'Review time')
    for r in records:
        k=r['slot']
        row=slots[k]
        call=blind['calls'][k]
        t=r['transition']
        check(book.sources[k].payload==r['seal'] and
              all(row[key]==r[key] for key in ('condition','pair','goal','group','layout'))
              and call==dict(answer=r['answer'],packet=r['packet']) and r['answer'] in ('s','m','u')
              and r['seat']==(r['clear'] and r['answer']=='s')
              and r['hold']==(45 if r['status']=='withdrawn' else 0)
              and (r['packet'] is not None)==bool(r['hold']) and (r['hold'] or r['answer']=='u')
              and r['written']==sum(r[x] for x in ('grasp','carry','place','hold'))
              and r['calls']==r['learned']+r['teaching']-int(t is not None)
              and r['calls']-r['written']+r['hold'] in (0,1),'Incomplete row')
        if t is None:
            check(not r['teaching'] and not r['clear'] and r['request'] is None
                  and r['opened'] is None,'Invented teaching')
        else:
            check(r['learned']==t+1 and r['teaching']>0 and t>=r['grasp']+r['carry']
                  and (r['request'] is None or r['request']==p.CONDITIONS[r['condition']])
                  and (r['opened'] is None or r['request'] is not None and r['opened']>r['request'])
                  and (not r['clear'] or (r['opened'] is not None and r['eligible_entry']
                       and r['rise']<2 and r['hold']==45 and r['last']=='finish')),'Handover accounting')
        if full:raw(row,r,call)
    return data,blind


def movie(records,blind):
    selection=read(film.AUTH)
    receipt=read(film.RECEIPT)
    lookup={r['slot']:r for r in records}
    check(selection['pairs']==film.selected() and selection['time_ns']<blind['created']
          and selection['script']==digest(p.HERE/'continuation_film.py')
          and selection['schedule']==digest(p.SCHEDULE) and receipt['sha']==digest(film.FILE)
          and receipt['verdict']==digest(p.RESULT) and receipt['selection']==digest(film.AUTH)
          and not receipt['task_credit'] and not receipt['external'],'Changed video')
    frames=0
    for pair,c in zip(selection['pairs'],receipt['chapters'],strict=True):
        a,b=[lookup[k] for k in pair]
        check(c==dict(start=frames,slots=pair,layout=a['layout'],goal=a['goal'])
              and a['pair']==b['pair'],'Frame list')
        frames+=75+max(0 if r['transition'] is None else r['written']-r['transition'] for r in (a,b))
    check(frames==receipt['frames'],'Video duration')
    return frames


def study(data,blind,full):
    protocol=read(fit.AUTH)
    verify(ROOT,protocol['sources'],full)
    check(protocol['time_ns']<blind['created'] and
          not any(protocol[k] for k in ('live','training','external','promotion','confirmation')),
          'Late protocol or wrong scope')
    if not data['summary']['permits_learning_study']:
        check(not any(f.exists() for f in (fit.LOCK,fit.RESULT,fit.CACHE,fit.STORE)),
              'Learning from a rejected exercise')
        return None
    lock=read(fit.LOCK)
    verify(ROOT,lock['sources'],full)
    frozen=read(fit.CACHE)
    result=read(fit.RESULT)
    records={r['slot']:r for r in data['records']}
    check(lock['time_ns']>blind['created'] and lock['role']=='actor_rollin_fit' and
          lock['groups']==sorted({r['group'] for r in records.values()}) and
          lock['head']==frozen['head']==data['head'] and
          result['lock']==frozen['lock']==digest(fit.LOCK) and result['features']==digest(fit.CACHE)
          and set(frozen['files'])=={k+'.pt' for k in records} and frozen['assigned']==112
          and set(frozen['active'])==set(records).difference(frozen['absent']) and
          frozen['ticks']==sum(frozen['active'].values()) and
          not any(v[k] for v in (result,lock) for k in ('live','external','promotion','confirmation')),
          'Learning sources')
    cfg=read(fit.PLAN)
    expected={f'{i}/{a}/P1-{seed}/place.pt' for i in range(4) for a in cfg['arms'] for seed in cfg['seeds']}
    check(set(result['checkpoints'])==expected and len(expected)==24 and
          {r['slot'] for r in result['records']}==set(records),'Missing checkpoint or case')
    for r in result['records']:
        k=r['slot']
        source=records[k]
        check(r['parent']==source['group'] and r['condition']==source['condition']
              and r['clear']==source['clear'] and r['present']==(k in frozen['active'])
              and (not r['present'] or all(r[m]['n']==frozen['active'][k] for m in ['frozen',*cfg['arms']])),
              'Different held state')
    check(fit.metrics.summary(result['records'],result['reports'])==result['summary'],
          'Mismatched eligibility')
    if full:
        verify(fit.FEATURES,frozen['files'],True)
        verify(fit.MODELS,result['checkpoints'],True)
        fit.cache(replay=True)
        check(fit.evaluate()==result,'Changed model readout')
    return result['summary']


def audit(full=False):
    previous=read(p.past.REPORT/'verification.json')
    verify(ROOT,previous['artifacts'],full)
    check(not previous['summary']['fit']['allows_refit'] and not previous['promotion'],'Changed predecessor')
    data,blind=practice(full)
    out=dict(starts=previous['summary']['starts']+len(data['records']),stage='M2',practice=data['summary'],
             video_frames=movie(data['records'],blind),fit=study(data,blind,full),writes=tables.tables(full),
             qualified=False,task_credit=False,live_permission=False,routing=False,
             promotion=False,phase_E_open=False,confirmation=False)
    path=R/'verification.json'
    if path.exists():
        receipt=read(path)
        check(receipt['summary']==out and not receipt['promotion'] and not receipt['confirmation'],
              'Published summary drift')
        verify(ROOT,receipt['artifacts'],full)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--status',action='store_true')
    args=parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        value=status() if args.status else audit(args.full)
    print(json.dumps(value,indent=2))
