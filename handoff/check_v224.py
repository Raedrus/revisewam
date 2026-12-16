"""Read-only verification of the signed two-timescale development screen. Never starts Isaac Sim."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import verify
from training.revision_v22.entry_audit import compatible
from training.revision_v224 import collect as c,export,film,score_recovery as scoring
from training.revision_v224.common import (REPORT,ROOT,AUTH,MOTION,LOCK,BLIND,PLAN,SCHEDULE,RESULT,
    SEEDS,CYCLE,cfg,check,serial,digest,load)
from training.revision_v224.interruption import RECORD,KEY


def matches(rows):
    limits=load(c.MATCH)['matching']
    for d in range(6):
        group=[x for x in rows if x['draw']==d and x['slot']!=KEY]
        for x in group:
            a=compatible(group[0]['reset'],x['reset'],limits)
            b=all(compatible(r['reset'],x['reset'],limits) for r in group)
            check(x['available_match']==a and x['available_strict']==b and x['matched']==(d>0 and a)
                  and x['strict']==(d>0 and b),'Post hoc matching change')


def validate(full=False):
    f,m,q,s,a,i,x,b,e,result=map(load,(AUTH,LOCK,MOTION,SCHEDULE,c.ledger.signed(CYCLE),RECORD,
        REPORT/'interrupted-readout.json',BLIND,export.RAW,RESULT))
    params=cfg()
    for data in (f,q,i,x):verify(ROOT,data['sources'],full)
    verify(ROOT,i['original'],full)
    book=c.ledger.authorize(CYCLE,c.history(),use='screen')
    check(a['plan']==digest(PLAN) and a['rows']==digest(serial(s['rows'])) and
          a['bundle']==q['identity']==digest(serial([params['actor'],digest(LOCK),digest(PLAN)]))
          and m['fit']==digest(AUTH) and b['head']==book.head and b['authority']==digest(MOTION)
          and b['interruption']==x['interruption']==digest(RECORD) and i['slot']==KEY
          and i['charged'] and not i['replaced'] and e['lock']==digest(BLIND) and e['models']==digest(LOCK),
          'Unsigned inputs')
    check(f['time']<m['time']<a['created']<q['registered']<book.sources[KEY].begun<i['created']<x['created']
          and x['created']<min(v.begun for k,v in book.sources.items() if k!=KEY)
          and max(v.finished for v in book.sources.values())<b['closed'],'Chronology drift')
    check(len(f['rows'])==84 and len({r['lineage']['slot'] for r in f['rows']})==84
          and len({r['lineage']['parent'] for r in f['rows']})==6
          and all(r['lineage']['role']=='A_fit' and r['lineage']['slot'] not in book.sources
                  and r['lineage']['parent'] not in book.parents and r['lineage']['finished']<f['time']
                  for r in f['rows']),'Reused evidence')
    check(len(m['weights'])==6 and all(m['weights'][f'{j}-{seed}']['episodes']==n
          for j,n in enumerate((84,80)) for seed in SEEDS),'Missing fit')
    check((not full or s==c.schedule()) and len(s['rows'])==len(book.sources)==len(e['rows'])==42
          and len(book.parents)==6 and {k for k,v in book.sources.items() if v.state=='interrupted'}=={KEY}
          and Counter((r['draw'],tuple(r['goal'])) for r in e['rows'])==
          Counter((d,tuple(g)) for d in range(6) for g in params['actions']),'Changed menu or missing start')
    for plan,r in zip(s['rows'],e['rows'],strict=True):
        k=r['slot']
        check(all(plan[h]==r[h] for h in ('slot','index','draw','goal')) and
            book.slots[k].parent==plan['group'] and plan['role']=='intervention_test'
            and book.slots[k].preparation==digest(serial(plan['jitter']))
            and r['calls'] in (r['writes'],r['writes']+1)
            and r['writes']==sum(v['ticks'] for v in r['stages'].values()),'Disconnected action')
        if k==KEY:
            check(not r['writes'] and not r['calls'] and not r['forecasts'] and not r['matched']
                  and r['status']=='interrupted','Missing charge')
            continue
        check(set(r['forecasts']) in ({'0'},{'0','1'}),'No forecast')
        for stage,data in r['forecasts'].items():
            count=7 if stage=='0' else 1
            for z in data['seeds'].values():
                check(len(z['ticks'])==count and max(z['ticks'])<=18 and
                      set(z['arms'])==(set(scoring.NAMES)-({'shuffled'} if stage=='1' else set())),
                      'Control coverage')
                for array in z['arms'].values():
                    check(np.shape(array)==(count,12) and np.isfinite(array).all() and
                          np.allclose(np.array(array)[:,8:].sum(1),1.,atol=1.e-6),'Invalid readout')
                blind=np.array(z['arms']['blind'])
                check(np.max(np.ptp(blind,axis=0))<=.001,'Action exposed to blind control')
    matches(e['rows'])
    n=export.verify_dispatch(e['rows'],load(export.PROOF),book)
    check(serial(scoring.compute())==serial(result),'Readout drift')
    for path,data in export.tables(e['rows'],result).items():
        check(data==path.read_bytes(),'Table drift')
    clip=load(film.RECEIPT)
    check(clip['sha']==digest(film.VIDEO) and clip['sensor']==digest(RESULT)
        and clip['selection']==digest(film.SELECTION) and load(film.SELECTION)['draw']==1
        and [z['slots'] for z in clip['chapters']]==[[u['first'],u['second']]
              for u in result['effects']['lift']['contrasts'] if u['draw']==1]
        and sum(z['frames'] for z in clip['chapters'])==clip['frames'],'Movie provenance')
    check(not any(result[k] for k in ('incremental','external','task_credit','routing','promotion','confirmation'))
          and not any(q[k] for k in ('fit','external','confirmation','routing','promotion'))
          and not m['promotion'] and not e['promotion'] and not f['task_fit'],'Unsupported permission')
    if full:
        from training.revision_v224 import replay_recovery,fit
        check(fit.enroll()==f['rows'],'Changed fit input')
        replay_recovery.run(True)
    summary=dict(assigned=42,calls=result['calls'],writes=result['writes'],forecasts=n,exits=result['exits'],
                 checks=result['checks'],incremental=result['incremental'],height=result['height'],promotion=False)
    path=REPORT/'verification.json'
    if path.exists():
        record=load(path)
        check(summary==record['summary'],'Summary mismatch')
        verify(ROOT,record['artifacts'],full)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    print(json.dumps(validate(parser.parse_args().full),sort_keys=True))
