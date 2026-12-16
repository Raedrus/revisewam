"""Replay and seal before independent scoring. No access to physical outcomes."""
from unittest.mock import patch
import time,sys
import cv2
import numpy as np
from training.revision_v22 import reviewer
from training.revision_v22.entry_audit import compatible
from training.revision_v225 import live,audit,ledger
from .common import *
from . import execute,port

PROOF=REPORT/'evidence.json'
CACHE=BASE/'replayed'


def verify_trial(row,actor,judge):
    # Only change the input locations. Use the exact preceding decision-to-command auditor.
    with patch.multiple(live,RECORDS=STORE,AUTHORITY=REGISTER,BLIND=BLIND):
        x=audit.audit(row,actor,judge)
    if x['predictions']:
        proofs=[v['comparison'] for v in x['first']['details']['grasp']]
        for v in proofs:
            check(v['arm']==row['arm'],'Unexpected arm')
        x['predictions']={k:np.mean([p['values'][k] for p in proofs],axis=0).tolist() for k in port.ARMS}
        a=x['predictions'][row['arm']]
        check(np.allclose(x['first']['scores'][:7],np.mean([np.array(p['values'][row['arm']])*v['preference'][0]
                     for p,v in zip(proofs,x['first']['details']['route'],strict=True)],axis=0),atol=1.e-6),
             'Wrong action scores')
    return x


def run(full=False):
    cv2.setNumThreads(1)
    rows=execute.jobs()
    by_key={r['slot']:r for r in rows}
    book=ledger.open_book(CYCLE,execute.history())
    if full:check(LOCK.exists(),'Unsealed collection')
    with port.client() as actor,reviewer.clean() as judge:
        for i in range(len(rows)):
            source=PRIOR/'signed-sources'/CYCLE/f'{i:05d}.json'
            while not source.exists():time.sleep(3)
            record=load(source)
            ledger.ingest(book,record)
            key=record['source']['slot']
            while not (BLIND/(key+'.json')).exists():time.sleep(.5)
            file=CACHE/(key+'.json')
            if full or not file.exists():
                x=verify_trial(by_key[key],actor,judge)
                if full:check(serial(x)==file.read_bytes(),'Changed trajectory')
                else:publish(file,x)
            check(load(file)['seal']==book.sources[key].payload,'Unsigned replay')
            print('REPLAY',i+1,len(rows),flush=True)
    while not LOCK.exists():time.sleep(3)
    signed=ledger.authorize(CYCLE,execute.history())
    ledger.permit(signed,'intervention_test','screen',list(book.slots))
    notes=load(LOCK)
    check(notes['head']==signed.head and notes['authority']==digest(REGISTER),'Release not closed')
    records=[load(CACHE/(r['slot']+'.json')) for r in rows]
    check(all(r['blind']==notes['rows'][r['slot']] for r in records),'Reviewer changed')
    payload=dict(records=records,lock=digest(LOCK))
    if full:check(PROOF.read_bytes()==serial(payload),'Replay drift')
    else:publish(PROOF,payload)


def table(rows,keys):
    output={}
    for method in port.ARMS:
        samples=[r for r in rows if r['arm']==method]
        check(len(samples)==len({(r['layout'],r['draw']) for r in samples})==8,'Incomplete method')
        output[method]=dict(choices={side:[x['choice'] for x in samples if x['layout']==side] for side in ('IO','OI')},
             **{k:sum(bool(x[k]) for x in samples) for k in keys})
    return output


def compare(rows,field):
    limits=load(live.b.entry_audit.MATCH)['matching']
    output={}
    for k in ('parent','direct','swapped'):
        pairs=[]
        for draw in range(4):
            for side in ('IO','OI'):
                g={r['arm']:r for r in rows if (r['draw'],r['layout'])==(draw,side)}
                a,b=g['matched'],g[k]
                pairs.append(dict(draw=draw,layout=side,match=compatible(a['reset'],b['reset'],limits),
                         different=a['choice']!=b['choice'],result=int(a[field])-int(b[field])))
        valid=[p for p in pairs if p['match']]
        output[k]=dict(pairs=pairs,n=len(valid),changed=sum(r['different'] for r in valid),
            won=sum(r['result']>0 for r in valid),lost=sum(r['result']<0 for r in valid))
    return output


def results():
    proof=load(PROOF)
    check(proof['lock']==digest(LOCK) and len(proof['records'])==32,'Missing evidence')
    r=proof['records']
    metrics=table(r,['release','sensor'])
    contrasts=compare(r,'release')
    paired=all(v['n']==8 and v['won']>v['lost'] for v in contrasts.values())
    proposed=[x for x in r if x['arm']=='matched']
    threshold=metrics['matched']['release']>=6 and all(any(y['release'] for y in proposed if y['layout']==s)
             for s in ('IO','OI'))
    return dict(proof=digest(PROOF),arms=metrics,pairs=contrasts,release_screen=threshold,
            incremental_screen=paired,qualification=False,promotion=False,confirmation=False,
            full=sum([e[1] for e in x['entries']]==[0,1,2] for x in proposed),
            calls=sum(x['calls'] for x in r),applied=sum(x['writes'] for x in r),
            active=sum(x['active'] for x in r),frames=sum(x['frames'] for x in r))


def verify_results():
    held=load(RESULT)
    check(held.pop('created')>load(LOCK)['time'] and serial(held)==serial(results()),'Readout drift')


if __name__=='__main__':
    if sys.argv[1]=='record':
        if not PROOF.exists():run()
        if not RESULT.exists():publish(RESULT,dict(results(),created=time.time_ns()))
    else:run(True)
    verify_results()
