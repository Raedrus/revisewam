"""Read-only post-run verifier for the supported cohort, separate from all model services."""
from collections import Counter
import argparse
import json
from .contracts import REPORT,load,digest,check
from .joint import SCHEDULE,SLOTS,BLIND,AUTH
from .joint_audit import verified,LOCK,RESULT
from training.revision_v21.journal import consumed


def audit(full=False,external=False):
    ctx,rows=verified()
    data=load(RESULT)
    ledger=load(LOCK)
    check(data['lock']==digest(LOCK) and data['assigned']==ctx['assigned']==len(rows)==168 and
          not data['promotion'] and not data['confirmation'],'Not a motor development screen')
    counts=Counter()
    for r,t,item in zip(rows,data['records'],ledger['cases'],strict=True):
        f=SLOTS/r['slot']
        assignment=load(f/'started.json')
        check(assignment['started_ns']>ctx['registered_ns'] and t['slot']==r['slot'] and
              t['seal']==item['seal']==digest(f/'seal.json') and t['lock']==data['lock'],
              'Assignment changed')
        if full:
            check(consumed(f,r,digest(AUTH)),'Raw seal changed')
        status=t['status']
        n=t['written']
        q=load(f/'outcome.json')
        review=load(BLIND/(f.name+'.json'))
        check(q['status']==status==review['status'] and q['ticks']==n and
              t['events']['visual']==review['answer'] and review['locked_ns']>q['finished'] and
              (status=='withdrawn')==(review['packet'] is not None) and
              t['commands']==n-(45 if status=='withdrawn' else 0)+int(status.startswith('abort_')),
              'Incorrect decision or command count')
        counts[status]+=1
    check(sum(t['commands'] for t in data['records'])==data['commands'] and
          sum(t['written'] for t in data['records'])==data['writes'],'Aggregate counts')
    summary=dict(assignment=load(SCHEDULE)['root'],head=ledger['head'],closed=len(rows),raw=full,
                 unresolved_similarities=len(ledger['duplicates']),commands=data['commands'],
                 physical_writes=data['writes'],statuses=dict(counts),sensor_screen=data['sensor_screen'],
                 promotion=False,confirmation=False)
    if external:
        path=REPORT/'supported-motor-external.json'
        grades=load(path)
        check(grades['decision']==digest(RESULT) and grades['signed']>ledger['signed_ns'],
              'No prior sensor lock')
        for g,t in zip(grades['rows'],data['records'],strict=True):
            check(g['slot']==t['slot'] and g['sensed']==t['events']['Y']['value']
                  and g['raw']==t['events']['visual'] and g['scored']==(t['status']=='withdrawn'),
                  'Wrong grade pairing')
        summary['scoring_only']=digest(path)
        film=REPORT/'supported-placement-film.json'
        if film.exists():
            a=load(film)
            pick=REPORT/'placement-film-selection.json'
            choice=load(pick)
            check(choice['authority']==digest(AUTH) and len(a['selection'])==2 and
                  set(a['selection'])==set(choice['selected']) and a['auth']==digest(pick) and
                  a['physical']==digest(path) and not a['model_routed'] and
                  a['movie']==digest(REPORT/'supported-placement.mp4'),'Recording detached')
            summary['recording']=a['movie']
    return summary


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--full',action='store_true')
    cli.add_argument('--external',action='store_true')
    print(json.dumps(audit(**vars(cli.parse_args())),indent=2))
