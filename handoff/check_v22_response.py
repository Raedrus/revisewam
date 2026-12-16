"""Read-only intervention verifier. The diagnostic never releases a policy or scores seating."""
from collections import Counter
from pathlib import Path
import argparse
import csv
import io
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from handoff.check_v22_release import ROOT,check,digest,verify,read
from training.revision_v22 import completion_response as r,response_movie as film
from training.revision_v22.contracts import digest as sha,serial

TABLE=r.REPORT/'responses.csv'


def roster(full):
    protocol=read(r.PROTOCOL)
    auth=read(r.AUTH)
    before=read(r.t.REPORT/'verification.json')
    for sources in (protocol['sources'],auth['sources'],before['artifacts']):verify(ROOT,sources,full)
    cert=read(r.ledger.signed(r.CYCLE))
    rows=read(r.SCHEDULE)['rows']
    slots={v['slot']:v for v in rows}
    history=r.history()
    b=r.ledger.open_book(r.CYCLE,history)
    check(protocol['created']<read(r.t.BLIND)['created']<cert['created']<auth['time_ns']
          and cert['rows']==protocol['rows']==sha(serial(rows)) and cert['plan']==digest(r.PLAN)
          and cert['bundle']==auth['bundle']==sha(serial([auth['models'],digest(r.PROTOCOL)]))
          and len(set(auth['models'].values()))==2 and auth['role']=='intervention_test'
          and not any(auth[k] for k in ('external','training','promotion','confirmation'))
          and not before['summary']['validation']['allows_qualification'],
          'Invalid intervention scope')
    check(len(rows)==len(slots)==48 and set(slots)==set(b.slots) and len(b.parents)==3,'Wrong population')
    for g in b.parents:
        expected=Counter((rack,z,policy,mode) for rack in ('IO','OI') for z in (13,17)
                for policy in r.POLICIES for mode in r.MODES)
        actual=Counter((a['layout'],a['goal'][1],a['policy'],a['condition']) for a in rows if a['group']==g)
        check(expected==actual,'Incomplete design')
    for k,row in slots.items():
        a=b.slots[k]
        pair=sha(serial([r.CYCLE,a.parent,row['layout'],row['goal'][1]]))
        check(a.role==row['role']=='intervention_test' and a.lane=='route' and
              a.cycle==r.CYCLE and a.bundle==cert['bundle'] and a.parent==row['group']
              and a.preparation==sha(serial(row['jitter'])) and row['goal'][0]==12 and
              pair==row['pair'] and k==sha(serial([pair,row['policy'],row['condition']])),
              'Different allocation')
    if full:check(r.jobs()==rows,'Different draw or weights')
    return slots,b


def status():
    slots,b=roster(False)
    for f in sorted((r.OUT/'signed-sources'/r.CYCLE).glob('*.json')):
        r.ledger.ingest(b,read(f))
    return dict(assigned=len(slots),signed=len(b.sources),closed=r.ledger.locked(r.CYCLE).exists(),
                audited=r.RESULT.exists(),task_credit=False)


def check_raw(row,item):
    path=r.STORE/row['slot']
    check(digest(path/'seal.json')==item['seal'],'Changed underlying source')
    verify(path,read(path/'seal.json'),True)
    m=r.unpack(path/'motion.npz')
    issued=r.prefix.written(path,m)
    log=np.fromfile(path/'motor.bin',r.executor.LOG)
    info=read(path/'outcome.json')
    requested=np.fromfile(path/'learner.bin','<f4').reshape(-1,r.executor.FLOATS)
    n=len(issued)-item['hold']
    check(len(log)==item['calls'] and len(log) in (n,n+1) and len(issued)==item['written']
          and not log['override'].any() and np.array_equal(log['target'][:n],issued[:n])
          and np.array_equal(log['stage'][:n],m['stage'][:n]) and
          info['engineered_control'] and info['source']=='delay_assay' and info['role']==row['role']
          and info['condition']==row['condition'] and info['bundle']==info['actor']==
          read(r.AUTH)['models'][row['policy']] and read(path/'command.json')['goal']==row['goal']
          and info['status']==item['status'],'Trace differs')
    if item['hold']:check(np.all(issued[-45:]==issued[-46]),'Changed hold')
    stage=None
    trigger=None
    count=seen=0
    for i,entry in enumerate(log):
        if stage!=entry['stage']:
            stage=entry['stage']
            severe=0
        command=entry['raw']
        proposed=command if stage!=2 else requested[seen]
        target,event,reason,severe,override=r.executor.guarded(m['q'][i],proposed,int(stage),'P1',severe)
        check(not override and reason==entry['reason'] and (i<n)==(event!=2 and severe<5),
              'Altered actor guard or veto')
        if stage==2:
            seen+=1
            if (trigger is None and event==0 and severe<5 and m['q'][i,7:].sum(dtype=np.float64)<.045
                and target[7:].sum(dtype=np.float64)>=.045):
                trigger=i
            forced=bool(trigger is not None and row['condition']=='delay' and i-trigger<36
                        and event==0 and severe<5)
            if forced:
                target[7:]=np.float32(.002)
                count+=1
        check(np.array_equal(entry['target'],target),'Change beyond the scheduled delay')
    check(count==info['assistance']==item['assisted'] and trigger==item['trigger']==info['trigger']
          and seen==len(requested)==item['proposed'],'Wrong timing or unlogged proposal')
    base={k:item[k] for k in ('slot','seal','calls','written','status','place','assisted','hold','trigger','proposed')}
    check(r.characterize(path,row,base)==item,'Different sensor trajectory')


def table(slots,records):
    index={a['slot']:a for a in records}
    buf=io.StringIO()
    fields=['slot','pair','group','layout','offset_mm','height_mm','policy','condition','status',
            'place','proposed','assisted','trigger','accepted','opened','finish','trigger_gap_mm',
            'min_gap_mm','rise_mm','finish_mm','settled_mm','dips','clear','closed_finish','valid_finish',
            'response','reason','calls','written','hold']
    writer=csv.DictWriter(buf,fieldnames=fields,extrasaction='ignore',lineterminator='\n')
    writer.writeheader()
    for k in slots:
        row=index[k]
        writer.writerow(dict(row,offset_mm=row['goal'][0],height_mm=row['goal'][1]))
    return buf.getvalue().encode()


def audit(full):
    slots,_=roster(full)
    book=r.signed_screen()
    d=read(r.RESULT)
    check(d['authority']==digest(r.AUTH) and d['head']==book.head and d['summary']==r.summary(d['records'])
          and set(slots)=={x['slot'] for x in d['records']} and not any(d[k] for k in
          ('task_credit','training','promotion','confirmation','external')),'Detached evidence')
    check(read(r.AUTH)['time_ns']<min(x.begun for x in book.sources.values()),'Unplanned start')
    for item in d['records']:
        row=slots[item['slot']]
        check(book.sources[item['slot']].payload==item['seal'] and
              all(item[k]==row[k] for k in ('group','pair','policy','condition','layout','goal')) and
              item['calls']-item['written']+item['hold'] in (0,1)
              and item['hold']==45*(item['status']=='withdrawn')
              and item['proposed'] in (item['place'],item['place']+1)
              and 0<=item['assisted']<=(36 if row['condition']=='delay' else 0)
              and (item['trigger'] is None or item['trigger']<item['written']-item['hold']),
              'Unaccounted motion')
        if full:check_raw(row,item)
    check(TABLE.read_bytes()==table(slots,d['records']),'Changed published table')
    verify(ROOT,read(film.AUTH)['sources'],full)
    selection=read(film.AUTH)
    movie=read(film.RECEIPT)
    chapters,n=film.segments({x['slot']:x for x in d['records']})
    check(selection['time_ns']<max(v.finished for v in book.sources.values()) and
          movie['frames']==n and movie['chapters']==chapters and movie['study']==digest(r.RESULT)
          and movie['sha']==digest(film.FILE) and movie['selection']==digest(film.AUTH) and
          not movie['task_credit'],'Changed film')
    prior=read(r.t.REPORT/'verification.json')['summary']
    result=dict(starts=prior['starts']+len(slots),signed_motor_starts=prior['signed_motor_starts']+len(slots),
           phase='M2',frames=n,response=d['summary'],prior_gate=prior['validation']['allows_qualification'],
           live_routing=False,task_credit=False,promotion=False,confirmation=False)
    proof=r.REPORT/'verification.json'
    if proof.exists():
        record=read(proof)
        verify(ROOT,record['artifacts'],full)
        check(record['summary']==result and not record['promotion'],'Receipt drift')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--status',action='store_true')
    args=parser.parse_args()
    print(json.dumps(status() if args.status else audit(args.full),indent=2))
