"""Check M2 demonstration censoring and read-only probe receipts. No robot entry point."""
from pathlib import Path
from collections import Counter
import argparse
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,read,check,digest,verify
from training.revision_v22 import finish_evidence as e


def audit(full):
    receipt=read(e.task.REPORT/'verification.json')
    verify(ROOT,receipt['artifacts'],full)
    authority=read(e.AUTH)
    verify(ROOT,authority['sources'],full)
    inventory=read(e.AUDIT)
    probes=read(e.LOCK)
    result=read(e.RESULT)
    check(not receipt['summary']['fit']['passed'] and probes['authority']==inventory['authority']==digest(e.AUTH)
          and probes['audit']==digest(e.AUDIT) and result['lock']==digest(e.LOCK) and
          not any(r[k] for r in (authority,inventory,probes,result)
                  for k in ('live','deployment','refit','promotion','external','qualification') if k in r),
          'Changed permissions or authority')
    tasks={r['slot']:r for r in read(e.S.SCHEDULE)['rows']}
    old={r['slot']:r for r in read(e.S.RESULT)['records']}
    check(set(tasks)==set(old)=={r['slot'] for r in inventory['records']} and
          len(inventory['records'])==len(tasks)==56 and
          inventory['counts']==dict(Counter(r['kind'] for r in inventory['records'])),'Different inventory')
    for row in inventory['records']:
        k=row['slot']
        check(row['ticks']==old[k]['count'] and row['group']==tasks[k]['group']
              and row['goal']==tasks[k]['goal'] and tasks[k]['role']=='demo_fit','Unassigned demonstration')
        if row['ticks']==0:
            check(row['kind']=='absent','Missing prefix')
            continue
        cutoff=row['after_command_mm']<110.
        check(row['first_row_finish']==1 and row['at_event_mm']<110 and
              row['kind']==('censored' if cutoff else 'observed') and
              row['finish_rows']==8 and row['censored_rows']==8*int(cutoff) and
              1<=row['withdraw_commands']<=95 and (not cutoff or row['withdraw_commands']==95),'Timeout drift')
    check(inventory['masked_event_rows']==sum(r.get('censored_rows',0) for r in inventory['records'])
          and inventory['command_rows']==sum(r['ticks'] for r in inventory['records']),
          'Changed action coverage')
    schedule={r['slot']:r for r in read(e.task.SCHEDULE)['rows']}
    earlier={r['slot']:r for r in read(e.task.RESULT)['records']}
    check(len(schedule)==len(result['records'])==112 and
          set(schedule)==set(earlier)=={r['slot'] for r in result['records']} and
          {v['group'] for v in schedule.values()}.isdisjoint(v['group'] for v in tasks.values())
          and result['counts']==dict(Counter(r['state'] for r in result['records'])),'Changed exercise')
    arms={path+'_'+label for path in ('trunk','local') for label in ('original','censored')}
    check(set(probes['probes'])==arms and set(result['summary'])==arms|{'unchanged'},'Unregistered readout')
    for path in ('trunk','local'):
        for a,b in zip(probes['probes'][path+'_original'],probes['probes'][path+'_censored'],strict=True):
            check(a['centre']==b['centre'] and a['scale']==b['scale'] and
                  max(a['gradient'],b['gradient'])<1e-6 and
                  len(a['centre'])==(128 if path=='trunk' else 6),'Different design')
        check(len(probes['probes'][path+'_original'])==3,'Missing actor')
    for row in result['records']:
        k=row['slot']
        expected='absent' if earlier[k]['transition'] is None else 'observed' if earlier[k]['clear'] else 'veto'
        check(row['state']==expected and schedule[k]['role']=='actor_rollin_fit' and
              all(row[name]==schedule[k][name] for name in ('group','goal','condition')) and
              set(row['measures'])==(set(result['summary']) if expected=='observed' else set()),
              'Unsupported projection')
        for v in row['measures'].values():
            z=v['height_mm']
            check(v['outcome']==('missing' if z is None else 'valid' if z>=90 else 'low') and
                  (v['tick'] is None)==(z is None)==(v['early_ticks'] is None),'Inconsistent finish')
    for key,counts in result['summary'].items():
        vals=[r['measures'][key] for r in result['records'] if r['measures']]
        check(counts==dict(Counter(v['outcome'] for v in vals),before_open=sum(v['before_open'] for v in vals)),
              'Incorrect verdict')
    if full:
        check(e.audit()==inventory and e.estimate()==probes and e.evaluate()==result,
              'Raw evidence or numerical reproduction changed')
    summary=dict(assigned=inventory['counts'],projections=result['counts'],summary=result['summary'],
                 new_starts=0,live=False,refit=False,promotion=False,confirmation=False)
    path=e.REPORT/'verification.json'
    if path.exists():
        lock=read(path)
        verify(ROOT,lock['artifacts'],full)
        check(lock['summary']==summary and not lock['promotion'] and not lock['confirmation'],'Detached report')
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):out=audit(args.full)
    print(json.dumps(out,indent=2))
