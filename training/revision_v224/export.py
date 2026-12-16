"""Portable receipts and tidy tables, derived after the registered readout."""
import csv
from io import StringIO
from statistics import mean
from .common import (REPORT,RESULT,BLIND,LOCK,STORE,SEEDS,load,publish,check,digest,serial,cfg)

PROOF=REPORT/'dispatch.json'
RAW=REPORT/'evidence.json'
PAIRS=REPORT/'contrasts.csv'
RUNS=REPORT/'assignments.csv'


def extract(rows):
    dispatch={}
    for r in rows:
        folder=STORE/r['slot']
        seal=load(folder/'seal.json')
        notes={}
        for j,value in r['forecasts'].items():
            forecast=load(folder/f'forecast-{j}.json')
            check(forecast.pop('value')==value,'Mismatch in shadow forecast')
            proposed=load(folder/f'dispatch-{j}.json')
            w=folder/f'write-{j}.json'
            notes[j]=dict(header=forecast,proposed=proposed,write=load(w) if w.exists() else None)
        dispatch[r['slot']]=dict(seal=seal,invocations=notes)
    return dispatch


def verify_dispatch(rows,proof,book):
    lock=load(BLIND)
    identity=digest(LOCK)
    check(set(lock['rows'])==set(proof)==set(book.sources),'Incomplete forecast locks')
    n=0
    for row in rows:
        k=row['slot']
        note=proof[k]
        signed=book.sources[k]
        seal=note['seal']
        check(digest(serial(seal))==row['seal']==signed.payload and
              set(note['invocations'])==set(row['forecasts'])==set(row['stages']) and
              lock['rows'][k]=={a:b for a,b in seal.items() if a.startswith('forecast-')},
              'Missing or detached invocation')
        for j,data in note['invocations'].items():
            header,p,w=data['header'],data['proposed'],data['write']
            v=row['forecasts'][j]
            tick=0 if j=='0' else row['stages']['0']['ticks']
            check(header['tick']==tick and signed.begun<=header['issued_ns']<p['proposal_requested_ns']<signed.finished
                and digest(serial(dict(header,value=v)))==p['forecast']==seal[f'forecast-{j}.json']
                and digest(serial(p))==seal[f'dispatch-{j}.json'] and v['model']==identity
                and set(v['seeds'])==set(map(str,SEEDS)),'Stale, late or mismatched prediction')
            check((w is None)==(row['stages'][j]['ticks']==0),'Wrong first-write status')
            if w is not None:
                check(p['proposal_requested_ns']<w['before_ns']<signed.finished and
                      w['proposal']==seal[f'dispatch-{j}.json'] and w['intent']==seal['command.json'] and
                      digest(serial(w))==seal[f'write-{j}.json'],'Unbound first command')
            n+=1
    return n


def csv_bytes(lines):
    b=StringIO()
    writer=csv.writer(b,lineterminator='\n')
    writer.writerows(lines)
    return b.getvalue().encode()


def tables(rows,result):
    actions=cfg()['actions']
    modes=['blind','command','direct','fast','slow','combined','shuffled','hidden']
    pairs=[['scene','endpoint','change','x_a_mm','z_a_mm','x_b_mm','z_b_mm','matched','strict',
            'actual_px',*[k+'_mean_px' for k in modes],*[f'combined_{s}_px' for s in SEEDS]]]
    for name in ('lift','arrival'):
        for r in result['effects'][name]['contrasts']:
            a,b=[actions[k] for k in r['indices']]
            f=r['forecasts']
            forecast=([mean(f[k]) for k in modes]+f['combined']) if f else [None]*(len(modes)+3)
            pairs.append([r['draw']+1,name,r['kind'],*a,*b,r['matched'],r['strict'],r['actual'],*forecast])
    runs=[['scene','order','slot','x_mm','z_mm','status','actor_calls','writes','predictions','matched',
           'strict','lift_px','arrival_px','grasp_ticks','carry_ticks']]
    for r in rows:
        stages=r['stages']
        vals=[stages.get(k,{}).get('measurement',{}).get('midpoint_px') for k in ('0','1')]
        ticks=[stages.get(k,{}).get('ticks') for k in ('0','1')]
        runs.append([r['draw']+1,r['index']+1,r['slot'],*r['goal'],r['status'],r['calls'],r['writes'],
                     len(r['forecasts']),r['matched'],r['strict'],*vals,*ticks])
    return {PAIRS:csv_bytes(pairs),RUNS:csv_bytes(runs)}


if __name__=='__main__':
    from . import collect as c
    rows=load(RAW)['rows']
    r=load(RESULT)
    check(r['sensor_source']==digest(RAW),'Missing final readout')
    book=c.ledger.authorize(c.CYCLE,c.history(),use='screen')
    proof=extract(rows)
    count=verify_dispatch(rows,proof,book)
    for path,data in [(PROOF,serial(proof)),*tables(rows,r).items()]:
        if path.exists():check(data==path.read_bytes(),'Derived evidence differs')
        else:publish(path,data)
    print('Verified invocation receipts',count)
