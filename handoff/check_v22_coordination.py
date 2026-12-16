"""Read-only M2 coordination receipt audit. No simulator, training or control authority."""
import argparse
import contextlib
import sys
from pathlib import Path
import json
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,read,check,digest,verify
from training.revision_v22 import coord_practice as p,coord_queries as queries,coord_fit as fit
from training.revision_v22 import coord_film as film,coord_metrics as metrics
from training.revision_v22 import coord_native as native
from training.revision_v22 import coord_paths as paths,coord_table as table,coord_sensitivity as cues
from training.revision_v22.contracts import digest as sha,serial

R=p.REPORT


def enrollment(full):
    auth=read(p.AUTH)
    verify(ROOT,auth['sources'],full)
    roster=read(p.SCHEDULE)['rows']
    slots={r['slot']:r for r in roster}
    prior=p.space.previous()
    book=p.ledger.open_book(p.CYCLE,prior)
    cert=read(p.ledger.signed(p.CYCLE))
    check(cert['rows']==sha(serial(roster)) and cert['bundle']==auth['bundle']
          and cert['plan']==digest(p.PLAN) and set(slots)==set(book.slots) and
          len(slots)==len(roster)==64 and auth['assisted'] and auth['role']=='actor_rollin_fit'
          and not any(auth[k] for k in ('training','external','review','confirmation','promotion')),
          'Different roster or authority')
    check(auth['old_grid']==p.space.lattice(p.space.old_points()) and auth['old_grid']['at_most_one'],
          'Reset capacity calculation changed')
    for slot,row in slots.items():
        a=book.slots[slot]
        check(a.parent==row['group'] and a.role==row['role']==auth['role'] and
              a.lane=='actor' and a.cycle==p.CYCLE and a.bundle==auth['bundle']
              and a.preparation==sha(serial(row['jitter'])),'Source assignment changed')
    for group in book.parents:
        actual=Counter((r['layout'],tuple(r['goal']),r['condition']) for r in roster if r['group']==group)
        check(actual==Counter((rack,v,a) for rack in ('IO','OI') for v in p.GOALS for a in p.CLOCK),
              'Missing sibling')
    if full:check(roster==p.jobs(),'Assignment generator drift')
    return auth,slots,prior,book


def status():
    auth,slots,prior,book=enrollment(False)
    for path in sorted((p.OUT/'signed-sources'/p.CYCLE).glob('*.json')):
        p.ledger.ingest(book,read(path))
    return dict(assigned=len(slots),signed=len(book.sources),closed=p.ledger.locked(p.CYCLE).exists(),
                replayed=p.RESULT.exists(),fit_complete=fit.RESULT.exists(),live_permission=False)


def check_practice(full):
    auth,slots,prior,_=enrollment(full)
    book=p.ledger.authorize(p.CYCLE,prior)
    data=read(p.RESULT)
    records=data['records']
    check(data['summary']==p.summary(records) and data['head']==book.head
          and data['authority']==digest(p.AUTH) and set(slots)=={v['slot'] for v in records}
          and data['assisted'] and not any(data[k] for k in ('training','external','promotion','confirmation')),
          'Changed motor evidence')
    for v in records:
        k=v['slot']
        item=slots[k]
        check(v['seal']==book.sources[k].payload and v['rack']==item['layout']
              and all(item[name]==v[name] for name in ('pair','group','condition','goal'))
              and v['assisted'] in (v['place'],v['place']+1),'Different intervention or command log')
        check(v['hold']==(45 if v['status']=='withdrawn' else 0) and
              (v['request'] is None or v['opportunity'] is not None and
               v['request']>=v['opportunity']+p.CLOCK[v['condition']]) and
              (v['opened'] is None or v['request'] is not None and v['opened']>v['request']) and
              (v['upward'] is None or v['opportunity']<=v['upward'] and
               (v['request'] is None or v['upward']<=v['request'])),'Event order changed')
        if full:
            import numpy as np
            f=p.STORE/k
            check(digest(f/'seal.json')==v['seal'],'Changed archive')
            verify(f,read(f/'seal.json'),True)
            trace=p.unpack(f/'motion.npz')
            written=p.prefix.written(f,trace)
            raw=np.fromfile(f/'motor.bin',p.executor.LOG)
            active=int((trace['stage']<3).sum())
            check(len(raw)==v['calls'] and len(written)==v['written'] and
                  np.array_equal(written[:active],raw['target'][:active]) and
                  not raw['override'].any(),'Missing target')
            info=read(f/'outcome.json')
            check(info['status']==v['status'] and info['exercise']==v['condition'] and
                  info['role']=='actor_rollin_fit' and info['engineered_control']
                  and info['actor']==info['bundle']==auth['actor'],'Different actor')
            base={name:v[name] for name in ('slot','seal','calls','written','status','place','assisted','hold')}
            check(p.describe(item,base)==v,'Different measured response')
    return data


def check_query(full,records):
    auth=read(queries.AUTH)
    verify(ROOT,auth['sources'],full)
    data=read(queries.RESULT)
    check(data['authority']==digest(queries.AUTH) and data['head']==records['head'] and
          data['practice']==digest(p.RESULT) and data['summary']==queries.summarize(data['records']) and
          not any(data[k] for k in ('training','external','promotion','live')),'Incorrect label evidence')
    by={r['slot']:r for r in records['records']}
    for r in data['records']:
        src=by[r['slot']]
        check(r['group']==src['group'] and r['pair']==src['pair'] and r['layout']==src['rack'] and
              r['prompt_open']==(src['condition']=='prompt' and src['opened'] is not None)
              and (r['labels'] is None)==(not src['place']) and
              sum(r['events'].values())==sum(r['phase'].values())<=src['place'],'Incorrect query')
    if full:check(queries.evaluate()==data,'Changed supervision')
    return data


def check_fit(full,query):
    a=read(fit.AUTH)
    verify(ROOT,a['sources'],full)
    lock=read(fit.LOCK)
    verify(ROOT,lock['sources'],full)
    parity=read(native.LOCK)
    verify(ROOT,parity['sources'],full)
    native.exact_scope()
    check(parity['checkpoints']==0 and parity['training_contract']==digest(fit.LOCK) and
          parity['diagnosis']['actor_different']==0 and parity['diagnosis']['host_different']>0 and
          parity['diagnosis']['steps']==read(p.RESULT)['summary']['place'],
          'Unverified arithmetic change')
    data=read(fit.RESULT)
    check(data['authority']==digest(fit.LOCK) and data['parity']==digest(native.LOCK) and
          query['head']==lock['head'] and
          data['summary']==metrics.summary(data['records'],data['teaching']) and
          not any(data[k] for k in ('live','promotion','external','confirmation')),'Wrong learning claims')
    mapping={r['slot']:r for r in query['records']}
    registered={r['slot']:r for r in read(p.SCHEDULE)['rows']}
    good={r['pair'] for r in query['records'] if r['prompt_open']}
    check({r['slot'] for r in data['records']}==set(mapping),'Missing learner examples')
    for r in data['records']:
        k=r['slot']
        y=mapping[k]
        check(r['present']==(y['labels'] is not None) and r['parent']==y['group'] and
              r['arm']==registered[k]['condition'] and r['prompt_open']==y['prompt_open']
              and r['paired_abort']==(y['rise_abort'] and y['pair'] in good),'Different fold')
        if r['present']:
            for name in ('parent_policy','paired','prompt_only'):
                check(r[name]['prefix']==sum(y['events'].values()),'Different supervision mask')
    cfg=read(fit.PLAN)
    required={f'{i}/{name}/P1-{seed}/place.pt' for i in range(4) for name in cfg['arms'] for seed in cfg['seeds']}
    check(set(data['checkpoints'])==required and data['parent_error']<=.0001,'Missing checkpoint')
    if full:
        verify(fit.STORE,data['checkpoints'],True)
        check(native.evaluate(write=False)==data,'Different frozen outputs')
    return data['summary']


def check_film(records):
    a=read(film.AUTH)
    v=read(film.RECEIPT)
    all_rows=read(p.SCHEDULE)['rows']
    pairs=[[next(r['slot'] for r in all_rows if r['group']==all_rows[0]['group'] and
                  r['layout']==rack and r['goal']==list(goal) and r['condition']==arm)
            for arm in p.CLOCK] for rack in ('IO','OI') for goal in p.GOALS]
    check(a['pairs']==pairs and a['schedule']==digest(p.SCHEDULE) and
          a['created']<read(p.ledger.locked(p.CYCLE))['records'][-1]['stamp'] and
          a['script']==digest(p.HERE/'coord_film.py') and v['result']==digest(p.RESULT)
          and v['selection']==digest(film.AUTH) and v['sha']==digest(film.FILE)
          and not v['grade'] and not v['routing'],'Unbound film')
    index={r['slot']:r for r in records['records']}
    n=0
    for keys,c in zip(pairs,v['chapters'],strict=True):
        row=index[keys[0]]
        check(c['start']==n and c['slots']==keys and c['rack']==row['rack'] and
              c['goal']==row['goal'],'Chapter drift')
        n+=max(index[k]['place'] for k in keys)+60
    check(v['frames']==n,'Altered film length')
    return n


def diagnostics(full):
    evidence=read(paths.DATA)
    check(evidence['practice']==digest(p.RESULT) and evidence['image']==digest(paths.FIG)
          and evidence['script']==digest(p.HERE/'coord_paths.py') and not evidence['performance']
          and not evidence['training'] and not evidence['external'],'Different return path evidence')
    timing=read(table.RESULT)
    nested=table.timing(full)
    if full:
        check(dict(paths.facts(paths.details()),image=digest(paths.FIG))==evidence,
              'Different arm movement')
        check(nested==timing,'Different measured prompt exception')
    check(table.table()[0]==table.TABLE.read_bytes() and nested['csv']==timing['csv'] and
          nested['abort_offsets']==timing['abort_offsets'] and
          all(timing['prompt_exception'][k]==v for k,v in nested['prompt_exception'].items()),
          'Different educational timing report')
    a=read(cues.AUTH)
    verify(ROOT,a['sources'],full)
    d=read(cues.RESULT)
    expected={r['pair'] for r in read(queries.RESULT)['records'] if r['rise_abort']}
    check(d['authority']==digest(cues.AUTH) and d['post_hoc'] and a['post_hoc'] and
          d['summary']==cues.summary(d['records']) and {r['pair'] for r in d['records']}==expected
          and not any(d[k] for k in ('training','live','confirmation','external','promotion')),
          'Different intervention or scope')
    if full:check(cues.evaluate()==d,'Different recurrent sensitivity')
    return dict(timing=timing['abort_offsets'],returning=evidence['returned'],sensitivity=d['summary'])


def audit(full=False):
    prev=read(p.inventory.coverage.REPORT/'verification.json')
    verify(ROOT,prev['artifacts'],full)
    check(not prev['summary']['qualified'] and not prev['summary']['phase_E_open'],'Prior M2 result changed')
    data=check_practice(full)
    out=dict(starts=prev['summary']['cumulative_assignments']+len(data['records']),
             practice=data['summary'],video_frames=check_film(data),stage='M2',
             eligible_motor=False,learning_claim=False,routing=False,promotion=False,confirmation=False)
    if data['summary']['eligible']:
        query=check_query(full,data)
        out['queries']=query['summary']
        if query['summary']['eligible']:
            out['fit']=check_fit(full,query)
            if not out['fit']['allows_refit']:out['diagnostics']=diagnostics(full)
        else:check(not fit.RESULT.exists() and not fit.LOCK.exists(),'Unpermitted fit')
    else:check(not queries.RESULT.exists() and not fit.LOCK.exists() and not fit.RESULT.exists(),
               'Ineligible exercise used')
    lock=R/'verification.json'
    if lock.exists():
        pin=read(lock)
        check(pin['summary']==out and not pin['promotion'],'Published decision mismatch')
        verify(ROOT,pin['artifacts'],full)
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--status',action='store_true')
    ap.add_argument('--full',action='store_true')
    args=ap.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        result=status() if args.status else audit(args.full)
    print(json.dumps(result,indent=2))
