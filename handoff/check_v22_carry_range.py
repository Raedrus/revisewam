"""Offline verification of the CARRY practice registry, forecasts, actions and gates."""
from collections import Counter
from pathlib import Path
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,check,read,digest,verify
from training.revision_v22 import carry_range as t,carry_range_audit as audit
from training.revision_v22 import carry_range_forecast as fc,carry_range_fit as fit
from training.revision_v22 import carry_range_film as film,carry_range_tables as csv
from training.revision_v22.contracts import digest as sha,serial


def roster(full):
    prior=t.previous()
    book=t.ledger.open_book(t.CYCLE,prior)
    cert=read(t.ledger.signed(t.CYCLE))
    auth=read(t.AUTH)
    assignments=read(t.SCHEDULE)
    rows=assignments['rows']
    check(len(rows)==len(book.slots)==96 and len(book.parents)==6 and
          cert['rows']==sha(serial(rows)) and cert['plan']==digest(t.PLAN)
          and cert['bundle']==auth['actor']==read(t.roll.entry.AUTH)['actors']['arrival']
          and auth['created']>cert['created'] and assignments['film']==t.film(rows)
          and not any(auth[k] for k in ('confirmation','promotion','routing','external')),'Scope mismatch')
    for path in (t.AUTH,audit.LOCK,fc.AUTH,fit.AUTH):
        verify(ROOT,read(path)['sources'],full)
    slots={r['slot']:r for r in rows}
    check(set(slots)==set(book.slots),'Roster mismatch')
    check(Counter(r['layout'] for r in rows)=={'IO':48,'OI':48},'Unbalanced population')
    for g in book.parents:
        batch=[r for r in rows if r['group']==g]
        check(len({r['layout'] for r in batch})==1 and
              Counter((r['arm'],tuple(r['goal'])) for r in batch)==
              Counter((a,k) for a in t.ARMS for k in t.GOALS),'Mixed siblings')
    for k,r in slots.items():
        a=book.slots[k]
        pair=sha(serial([t.CYCLE,r['group'],r['layout'],r['goal']]))
        check(a.role==r['role']==auth['role']=='actor_rollin_fit' and a.lane=='actor' and
              a.parent==r['group'] and a.preparation==sha(serial(r['jitter'])) and a.cycle==t.CYCLE and
              a.bundle==auth['actor'] and r['match']==pair and sha(serial([pair,r['arm']]))==k and
              r['mode']=='flat2' and r['gap']==16,'Changed assignment')
    if full:check(rows==t.jobs(),'Schedule not reproducible')
    return slots,book,prior


def status():
    slots,book,_=roster(False)
    for f in sorted((t.OUT/'signed-sources'/t.CYCLE).glob('*.json')):
        t.ledger.ingest(book,read(f))
    return dict(assigned=len(slots),signed=len(book.sources),closed=t.ledger.locked(t.CYCLE).exists(),
                forecast_locked=fc.LOCK.exists(),audited=t.RESULT.exists(),promotion=False)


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


def validate(full=False,replay=False):
    slots,_,prior=roster(full)
    book=t.ledger.authorize(t.CYCLE,prior)
    results=read(t.RESULT)
    records=results['records']
    by={r['slot']:r for r in records}
    forecasts=read(fc.LOCK)
    check(min(s.begun for s in book.sources.values())>read(t.AUTH)['created']
          and max(read(p)['time_ns' if p==audit.LOCK else 'created'] for p in (audit.LOCK,fc.AUTH,fit.AUTH))
          <max(s.finished for s in book.sources.values()),'Registration timing')
    check(len(records)==len(slots) and set(slots)==set(by)==set(forecasts['data']) and
          book.head==results['head']==forecasts['head'] and forecasts['authority']==digest(fc.AUTH)
          and not forecasts['training'] and not forecasts['external'] and not results['routing'],'Source mismatch')
    for k,row in slots.items():
        r=by[k]
        check(all(row[key]==r[key] for key in ('match','group','goal','arm','layout')) and
              book.sources[k].payload==r['seal'] and
              (book.sources[k].state=='complete')==(r['status']=='carry_completed')==(r['arrival'] is not None)
              and (r['decision'] is not None)==(r['arrival'] is not None),'Changed attachment')
        if r['extra'] is not None:
            check(t.perturb(r['base'],r['arm'])==r['extra'] and r['base']+r['extra'][0]==r['total']
                  and abs(r['total'])<=12 and abs(r['extra'][1])<=8,'Excess authority')
        else:check(r['carry']==0,'Unspecified action')
        if full:physical(r)
    ok=fit.ensure_gate(results)
    verdict=read(fit.RESULT)
    check(fc.compare()==read(fc.RESULT) and verdict['trained']==ok and verdict['practice']==digest(t.RESULT)
          and verdict['authority']==digest(fit.AUTH) and not any(verdict[k] for k in
          ('live','promotion','external','confirmation')),'Different fit gate')
    if not ok:check(verdict['model'] is None and not fit.MODEL.exists(),'Fit despite failure')
    if full:
        expected,model=fit.evaluate()
        check(dict(expected,model=None if model is None else sha(serial(model)))==verdict and
              (model is None or read(fit.MODEL)==model),'Unreproducible training decision')
    if replay:
        check(fc.predict()==forecasts and audit.audit()==results,'Independent replay differs')
    check(csv.FILE.read_bytes()==csv.table(),'Table differs')
    record=read(film.RECEIPT)
    chapters,n=film.timeline(by,t.film(list(slots.values())))
    check(record==dict(frames=n,chapters=chapters,sha=digest(film.VIDEO),study=digest(t.RESULT),
          selection=digest(t.SCHEDULE),task_credit=False,external=False) and
          (not full or n==film.decode()),'Movie differs')
    summary=results['summary']
    return dict(assigned=len(slots),parents=len(book.parents),cycles=len(prior)+1,
                cumulative=sum(len(b.slots) for b in (*prior,book)),calls=summary['calls'],writes=summary['written'],
                primary=summary['primary'],fit_allowed=ok,trained=verdict['trained'],external=False,
                promotion=False,task_credit=False,confirmation=False,frames=n)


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
