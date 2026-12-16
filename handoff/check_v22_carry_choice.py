"""Offline verification of the held-out CARRY registry, forecasts, actions and gates."""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,check,read,digest,verify
from training.revision_v22 import carry_choice_live as t,carry_choice_audit as audit
from training.revision_v22 import carry_choice_media as film
from training.revision_v22.contracts import digest as sha,serial


def roster(full):
    prior=t.previous()
    book=t.ledger.open_book(t.CYCLE,prior)
    cert=read(t.ledger.signed(t.CYCLE))
    auth=read(t.AUTH)
    assignments=read(t.SCHEDULE)
    rows=assignments['rows']
    check(len(rows)==len(book.slots)==144 and len(book.parents)==6 and
          cert['rows']==sha(serial(rows)) and cert['plan']==digest(t.PLAN)
          and cert['bundle']==auth['bundle']==t.bundle() and auth['actor']==read(t.prev.AUTH)['actor']
          and auth['created']>cert['created'] and assignments['film']==t.film(rows)
          and not any(auth[k] for k in ('confirmation','promotion','routing','external')),'Scope mismatch')
    for path in (t.AUTH,audit.LOCK,t.package.AUTH,t.package.port.AUTH):
        verify(ROOT,read(path)['sources'],full)
    slots={r['slot']:r for r in rows}
    check(set(slots)==set(book.slots),'Roster mismatch')
    check(Counter(r['layout'] for r in rows)=={'IO':72,'OI':72},'Unbalanced population')
    for g in book.parents:
        batch=[r for r in rows if r['group']==g]
        check(len({r['layout'] for r in batch})==2 and
              Counter((r['layout'],r['arm'],tuple(r['goal'])) for r in batch)==
              Counter((l,a,(32,z)) for l in ('IO','OI') for a in t.ARMS for z in (13,17)),'Mixed siblings')
    for k,r in slots.items():
        a=book.slots[k]
        pair=sha(serial([t.CYCLE,r['group'],r['layout'],r['goal'][1]]))
        check(a.role==r['role']==auth['role']=='actor_valid' and a.lane=='actor' and
              a.parent==r['group'] and a.preparation==sha(serial(r['jitter'])) and a.cycle==t.CYCLE and
              a.bundle==auth['bundle'] and r['match']==pair and sha(serial([pair,r['arm']]))==k and
              r['mode']=='flat2' and r['gap']==16,'Changed assignment')
    if full:check(rows==t.jobs(),'Schedule not reproducible')
    return slots,book,prior


def status():
    slots,book,_=roster(False)
    for f in sorted((t.OUT/'signed-sources'/t.CYCLE).glob('*.json')):
        t.ledger.ingest(book,read(f))
    return dict(assigned=len(slots),signed=len(book.sources),closed=t.ledger.locked(t.CYCLE).exists(),
                forecast_locked=audit.FORECAST.exists(),audited=t.RESULT.exists(),promotion=False)


def physical(r):
    f=t.STORE/r['slot']
    verify(f,read(f/'seal.json'),True)
    check(digest(f/'seal.json')==r['seal'],'Changed source')
    info=read(f/'outcome.json')
    m=audit.unpack(f/'motion.npz')
    log=np.fromfile(f/'motor.bin',t.executor.LOG)
    actual=audit.clearance_replay.written(f,m)
    check(info['status']==r['status'] and info['source']=='actor' and info['arm']=='P1' and
          not info['assistance'] and not info['engineered_control'] and
          info['actor']==read(t.AUTH)['actor'] and read(f/'command.json')['goal']==r['goal'] and
          len(log)==r['calls'] and len(actual)==r['written'] and len(log)-len(actual) in (0,1)
          and np.array_equal(actual,log['target'][:len(actual)]) and
          np.array_equal(m['stage'],log['stage'][:len(actual)]) and
          np.isin(log['stage'],[0,1]).all() and not log['override'].any() and
          r['carry']==int((m['stage']==1).sum()),'Changed physical execution')
    count=0
    for i,z in enumerate(log):
        j=int(z['stage'])
        if i and log[i-1]['stage']!=j:count=0
        target,code,reason,count,override=t.executor.guarded(m['q'][i],z['raw'],j,'P1',count)
        check(not override and reason==z['reason'] and np.array_equal(target,z['target'])
              and (i==len(actual))==(code==2 or count>=5),'Guard mismatch')


    if r['commitment'] is not None:
        lock=read(f/'pre-carry.json')
        check(digest(f/'pre-carry.json')==r['commitment'] and lock['authority']==digest(t.AUTH)
              and lock['policy']==r['arm'] and t.select(lock['call'],r['arm'])==lock['selected']
              and lock['tick']==info['boundaries']['lift'],'Unbound commitment')
        if r['extra'] is not None:
            invoke=read(f/'invoked.json')
            check(invoke['commitment']==r['commitment'] and invoke['tick']==lock['tick']
                  and lock['created']<invoke['created']<info['finished']
                  and lock['selected']['requested_extra']==info['requested_extra']==r['extra']
                  and int(log[invoke['tick']]['stage'])==1,'Different invocation')
        else:check(not (f/'invoked.json').exists(),'Invocation after refusal')


def validate(full=False,replay=False):
    slots,_,prior=roster(full)
    book=t.ledger.authorize(t.CYCLE,prior,use='screen')
    result=read(t.RESULT)
    records=result['records']
    by={r['slot']:r for r in records}
    forecast=read(audit.FORECAST)
    check(read(t.AUTH)['created']<min(s.begun for s in book.sources.values()) and
          read(audit.LOCK)['time_ns']<max(s.finished for s in book.sources.values()),'Registration timing')
    check(len(records)==len(slots) and set(slots)==set(by)==set(forecast['calls']) and
          book.head==result['head']==forecast['head'] and forecast['authority']==result['authority']==digest(t.AUTH)
          and result['readout']==digest(audit.LOCK) and result['forecast']==digest(audit.FORECAST)
          and not forecast['external'] and not any(result[k] for k in
          ('promotion','training','confirmation','routing','external')),'Source mismatch')
    for k,row in slots.items():
        r=by[k]
        src=book.sources[k]
        check(all(row[key]==r[key] for key in ('match','group','goal','arm','layout')) and
              src.payload==r['seal'] and (src.state=='complete')==(r['status']=='carry_completed')==
              (r['arrival'] is not None) and (r['decision'] is not None)==(r['arrival'] is not None)
              and (r['commitment'] is not None)==r['lift_ok'],'Different attachment')
        if r['extra'] is not None:
            check(r['choices'][r['arm']]['extra']==r['extra'] and r['base']+r['extra'][0]==r['total'] and
                  abs(r['total'])<=12 and abs(r['extra'][1])<=8,'Invalid motion')
        else:check(r['carry']==0,'Motion without a goal')
        if full:physical(r)
    check(result['summary']==audit.summarize(records) and
          result['residual']==audit.residuals(records,forecast['calls']),'Changed measure')
    if replay:check(audit.predict()==forecast and audit.audit()==result,'Policy replay differs')
    check(film.CSV.read_bytes()==film.table(result),'Table differs')
    record=read(film.RECEIPT)
    chapters,n=film.timeline(by,t.film(list(slots.values())))
    check(record==dict(frames=n,chapters=chapters,sha=digest(film.VIDEO),study=digest(t.RESULT),
          selection=digest(t.SCHEDULE),task_credit=False,external=False) and
          (not full or n==film.decode()),'Movie differs')
    summary=result['summary']
    return dict(assigned=len(slots),parents=len(book.parents),cycles=len(prior)+1,
                cumulative=sum(len(b.slots) for b in (*prior,book)),calls=summary['calls'],writes=summary['written'],
                commitments=summary['commitments'],screen=summary['screen'],fit_effect=summary['fit_effect'],
                external=False,promotion=False,task_credit=False,confirmation=False,frames=n)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--status',action='store_true')
    cli.add_argument('--full',action='store_true')
    cli.add_argument('--replay',action='store_true')
    args=cli.parse_args()
    result=status() if args.status else validate(args.full or args.replay,args.replay)
    receipt=t.REPORT/'verification.json'
    if not args.status and receipt.exists():
        v=read(receipt)
        verify(ROOT,v['artifacts'],args.full or args.replay)
        check(v['summary']==result,'Changed receipt')
    print(json.dumps(result,sort_keys=True))
