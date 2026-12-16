"""Sensor outcomes first. This module cannot open the external scoring store."""
import time, sys
import numpy as np
from collections import Counter
from training.revision_v22.entry_audit import compatible
from .common import ROOT,check,load,digest,serial,publish
from . import live as t,audit


def paired(rows,field,others,limits):
    arms={}
    for name in others:
        contrasts=[]
        for draw in range(4):
            for side in ('IO','OI'):
                group={r['arm']:r for r in rows if r['draw']==draw and r['layout']==side}
                check(set(group)==set(t.ARMS),'Missing comparison')
                a,b=group['world'],group[name]
                contrasts.append(dict(draw=draw,layout=side,winner=a[field],control=b[field],
                    changed=a['choice']!=b['choice'],matched=b["reset"] is not None and a["reset"] is not None and compatible(a['reset'],b['reset'],limits),
                    delta=int(a[field])-int(b[field])))
        matches=[x for x in contrasts if x['matched']]
        arms[name]=dict(pairs=contrasts,matches=len(matches),different=sum(x['changed'] for x in matches),
              wins=sum(x['delta']>0 for x in matches),lost=sum(x['delta']<0 for x in matches),
              mean=float(np.mean([x['delta'] for x in matches])) if matches else None)
    return arms


def metrics(rows,fields):
    table={}
    for arm in t.ARMS:
        seen=[r for r in rows if r['arm']==arm]
        check(len(seen)==len({(r['draw'],r['layout']) for r in seen})==8,'Changed cohort')
        table[arm]=dict(n=len(seen),choices={side:[r['choice'] for r in seen if r['layout']==side]
            for side in ('IO','OI')},exits=dict(Counter(r['status'] for r in seen)),
            **{field:sum(bool(r[field]) for r in seen) for field in fields})
    return table


def analysis():
    proof=load(audit.PROOF)
    cfg=load(t.PROTOCOL)
    check(proof['lock']==digest(t.LOCK) and len(proof['records'])==cfg['attempts']==64,'Open cohort')
    rows=proof['records']
    from . import recovery
    recovery.verify_recovery()
    check([r['slot'] for r in rows if r['status']=='interrupted']==[recovery.KEY],'Unregistered loss')
    summary=metrics(rows,['release','sensor'])
    limits=load(t.b.entry_audit.MATCH)['matching']
    pairs=paired(rows,'release',[k for k in t.ARMS if k!='world'],limits)
    world=[r for r in rows if r['arm']=='world']
    switches=[r for r in world if r['predictions'] and
              np.argmax(r['predictions']['world'])!=np.argmax(r['predictions']['swapped'])]
    overlap=sum(r['ambiguous']>0 for r in world)
    result=dict(n=len(rows),arms=summary,release_pairs=pairs,switched_predictions=len(switches),
         competing_skills=overlap,ambiguous_exposures=sum(r['ambiguous'] for r in world),
         cold_cuts=sum(len(r['cuts']) for r in rows),actor_calls=sum(r['calls'] for r in rows),
         active=sum(r['active'] for r in rows),applied=sum(r['writes'] for r in rows),
         all_frames=sum(r['frames'] for r in rows),
         full_chain=sum([v[1] for v in r['entries']]==[0,1,2] for r in world),
         all_decisions_replayed=False,interrupted=1,replayed=63,proof=digest(audit.PROOF),external=False,qualified=False,
         admission=False,confirmation=False)
    result['screen']=dict(connection=any(r['choice'] and r['active'] for r in world),
        release=summary['world']['release']>=6 and all(any(r['layout']==s and r['release'] for r in world) for s in ('IO','OI')),
        added_value=bool(switches) and all(pairs[k]['matches']==8 and pairs[k]['wins']>pairs[k]['lost']
                        for k in ('direct','fixed','retrieval','swapped','endpoint')),
        routing_identifiable=overlap>=4)
    times=np.vstack([np.asarray(load(t.RECORDS/r['slot']/'outcome.json')['profiling_ns'],dtype=float).reshape(-1,6)
                     for r in rows if r['status']!='interrupted'])
    check(len(times)==result['active']-1,'Missing timings')
    result['timing']={}
    for title,records in [('fresh',times[times[:,0]==1]),('cached',times[times[:,0]==0])]:
        if not len(records):continue
        ms=records[:,1:]/1.e6
        result['timing'][title]=dict(count=len(ms),p50_95_99=np.percentile(ms,[50,95,99],axis=0).tolist(),
           cycle=np.percentile(ms.sum(1),[50,95,99]).tolist(),over_30hz=int((ms.sum(1)>1000/30).sum()))
    return result


def verify():
    r=load(t.RESULT)
    check(r.pop('closed')>load(t.LOCK)['time'] and serial(r)==serial(analysis()),'Altered sensor evaluation')
    return r


if __name__=='__main__':
    if sys.argv[1:]==['record']:publish(t.RESULT,dict(analysis(),closed=time.time_ns()))
    else:verify()
