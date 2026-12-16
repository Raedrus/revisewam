"""Read-only Candidate B verification. No simulator or motor enrollment."""
from pathlib import Path
from collections import Counter
import argparse
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,check,read,digest,verify
from training.revision_v221 import analysis
from training.revision_v221b import screen as t,readout,independent,media,tables
from training.revision_v22.contracts import digest as sha,serial
from training.revision_v22 import clearance_replay,joint_audit
from training.revision_v21 import executor


def roster(full):
    prior=t.history()
    book=t.ledger.open_book(t.CYCLE,prior)
    cert=read(t.ledger.signed(t.CYCLE))
    meta=read(t.AUTH)
    assignments=read(t.SCHEDULE)
    rows=assignments['rows']
    analysis.population(rows)
    check(set(book.slots)=={r['slot'] for r in rows} and len(book.parents)==4 and
          cert['rows']==sha(serial(rows)) and cert['plan']==digest(t.PLAN)
          and cert['bundle']==meta['bundle'] and meta['actor']==read(t.CONTRAST)['context']['bundle']
          and meta['bundle']==sha(serial([meta['actor'],meta['baseline'],'P1',meta['reviewer']]))
          and meta['reviewer']==read(t.prior.AUTH)['reviewer'] and meta['role']==t.ROLE
          and meta['created']>cert['created'] and assignments['film']==t.film(rows)
          and not any(meta[k] for k in ('confirmation','promotion','routing','training')),'Invalid scope')
    verify(ROOT,meta['sources'],full)
    verify(ROOT,read(readout.AUTH)['sources'],full)
    for r in rows:
        a=book.slots[r['slot']]
        pair=sha(serial([t.CYCLE,r['group'],r['layout']]))
        check(a.role==r['role']=='opportunity_dev' and a.lane=='route' and a.cycle==t.CYCLE
              and a.parent==r['group'] and a.preparation==sha(serial(r['jitter'])) and
              a.bundle==meta['bundle'] and r['match']==pair and r['slot']==sha(serial([pair,r['goal'],r['repeat']]))
              and r['arm']=='P1' and r['mode']=='free' and r['gap'] is None,'Wrong intervention')
    if full:check(t.jobs()==rows,'Nonreproducible draw')
    return rows,book


def status():
    rows,book=roster(False)
    for f in sorted((t.ledger.OUT/'signed-sources'/t.CYCLE).glob('*.json')):
        t.ledger.ingest(book,read(f))
    return dict(assigned=len(rows),signed=len(book.sources),closed=t.LOCK.exists(),
                sensor_locked=t.RESULT.exists(),scored=t.SCORE.exists(),promotion=False)


def motion(r):
    f=t.STORE/r['slot']
    verify(f,read(f/'seal.json'),True)
    m=readout.unpack(f/'motion.npz')
    out=read(f/'outcome.json')
    cmd=read(f/'command.json')
    log=np.fromfile(f/'motor.bin',executor.LOG)
    written=clearance_replay.written(f,m)
    n=len(written)-r['hold']
    check(len(written)==r['written'] and len(log)==r['calls'] and len(log) in (n,n+1)
          and out['source']==cmd['source']=='actor' and out['role']==t.ROLE and out['status']==r['status']
          and out['actor']==r['actor'] and out['bundle']==read(t.AUTH)['bundle'] and not out['assistance'] and not out['engineered_control']
          and cmd['goal']==r['goal'] and cmd['local']=={k:r['reset'][k] for k in cmd['local']}
          and np.array_equal(m['stage'][:n],log['stage'][:n]) and np.array_equal(m['q'][0],r['reset']['joints'])
          and np.array_equal(written[:n],log['target'][:n]) and not log['override'].any(),'Motor proof')
    check(r['hold']==(45 if r['status']=='withdrawn' else 0) and
          (r['hold']==0 or (np.all(written[n:]==written[n-1]) and np.all(m['stage'][n:]==3))),'Settlement')
    count=0
    for i,z in enumerate(log):
        stage=int(z['stage'])
        if i and stage!=log[i-1]['stage']:count=0
        target,code,reason,count,override=executor.guarded(m['q'][i],z['raw'],stage,'P1',count)
        check(not override and np.array_equal(target,z['target']) and z['reason']==reason
              and (i==n)==(code==2 or count>=5),'Different actuator guard')
    outcome=readout.reduce_events(readout.Scope(readout.SKILLS,True),joint_audit.turns(m,out),
            m['q'],m['targets'],joint_audit.termination(r['status']),r['rgb'])
    check(serial(outcome.pack())==serial(r['events']),'Event replay')


def validate(full,replay):
    rows,_=roster(full)
    book=t.authorized()
    lock=read(t.LOCK)
    s,g=tables.data()
    meta=read(t.AUTH)
    check(min(z.begun for z in book.sources.values())>meta['created']
          and read(readout.AUTH)['created']<max(z.finished for z in book.sources.values())
          and lock['closed_ns']>max(z.finished for z in book.sources.values()) and
          lock['closed_ns']<s['closed_ns']<g['created'] and lock['head']==book.head==s['head']
          and s['authority']==lock['authority']==digest(t.AUTH) and s['readout']==digest(readout.AUTH)
          and set(lock['sources'])==set(book.slots) and not any(s[k] for k in
          ('training','external','routing','promotion','confirmation')),'Timing or evidence boundary')
    records=s['records']
    flags=analysis.matching(records,read(t.entry_audit.MATCH)['matching'])
    for r,row in zip(records,rows,strict=True):
        src=book.sources[r['slot']]
        e=r['events']
        check(all(r[k]==row[k] for k in ('group','ordinal','slot','layout','match','goal','repeat'))
              and all(r[k]==v for k,v in flags[r['slot']].items())
              and src.payload==r['seal'] and r['actor']==meta['actor'] and r['lock']==s['lock']
              and lock['sources'][r['slot']]==r['blind'] and (src.state=='complete')==(r['status']=='withdrawn')
              and r['win'] is e['Y']['value'] and r['rgb']==e['visual'] and
              r['clear']==(e['O']['value'] is True and e['W']['value'] is True)
              and r['clear_miss']==(r['clear'] and e['S']['value'] is False),'Source or outcome drift')
        if full:motion(r)
    result=analysis.sensor_summary(records,s['summary']['contrast'],read(t.PLAN))
    stats=independent.describe(records,g['rows'])
    check(serial(result)==serial(s['summary']) and serial(stats)==serial(g['summary']),'Changed analysis')
    check(tables.tables(s,g)==(tables.STARTS.read_bytes(),tables.FIXED.read_bytes()),'Changed CSV')
    chapters,n=media.timeline(records,t.film(rows))
    check(read(media.RECEIPT)==dict(frames=n,chapters=chapters,sha=digest(media.VIDEO),sensor=digest(t.RESULT),
           independent=digest(t.SCORE),selection=digest(t.SCHEDULE),fps=30,speed=2),'Invalid movie')
    if full:
        score=independent.score()
        check(serial(score)==serial({k:v for k,v in g.items() if k!='created'}) and media.decoded()==n,
              'Different score or truncated clip')
    if replay:readout.replay(again=True)
    return dict(assigned=len(rows),signed=len(book.sources),parents=len(book.parents),actor=meta['actor'],
                calls=result['calls'],writes=result['writes'],sensor_wins=result['wins'],
                physical_wins=stats['wins'],false_calls=sum(len(y['false_rgb_seats']) for y in stats['audit'].values()),
                checks=result['checks'],sensor_pass=result['sensor_pass'],frames=n,training=False,
                promotion=False,confirmation=False,routing=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status',action='store_true')
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    summary=status() if args.status else validate(args.full or args.replay,args.replay)
    receipt=t.REPORT/'verification.json'
    if not args.status and receipt.exists():
        v=read(receipt)
        verify(ROOT,v['artifacts'],args.full or args.replay)
        check(v['summary']==summary and
              v['clean_screen']==(summary['sensor_pass'] and summary['false_calls']==0)
              and not v['training'] and not v['promotion'] and not v['confirmation'],'Changed verification')
        summary['clean_screen']=v['clean_screen']
    print(json.dumps(summary,sort_keys=True))
