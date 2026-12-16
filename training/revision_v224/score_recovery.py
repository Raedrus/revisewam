"""Paired first-observation action contrasts. Read only the closed, replayed population."""
from collections import Counter
import sys
import numpy as np
from .common import *
from .model import NAMES
from .audit import RAW


def mean(xs):
    xs=[v for v in xs if v is not None]
    return float(np.mean(xs)) if xs else None


def signal(x,threshold):
    return int(x>threshold)-int(x< -threshold)


def pair_table(rows,plan,when,sensitivity=False):
    field='0' if when=='lift' else '1'
    col=0 if when=='lift' else 6
    out=[]
    for d in range(6):
        block=[x for x in rows if x['draw']==d]
        anchor=block[0]
        bank={tuple(x['goal']):x for x in block}
        check(len(bank)==len(block)==7 and anchor['index']==0,'Missing observations')
        for i,(a,b) in enumerate(plan['pairs']):
            one,two=[bank[tuple(plan['actions'][u])] for u in (a,b)]
            def observed(x):
                return x['stages'][field]['measurement']['midpoint_px'] if field in x['stages'] else None
            x,y=observed(one),observed(two)
            diff=None if x is None or y is None else y-x
            if sensitivity and not anchor['forecasts']:anchor=block[1]
            fixed=anchor['forecasts']['0']['seeds'] if anchor['forecasts'] else None
            forecasts={name:[fixed[str(k)]['arms'][name][b][col]-fixed[str(k)]['arms'][name][a][col]
                            for k in SEEDS] for name in NAMES} if fixed else None
            out.append(dict(draw=d,pair=i,kind='offset' if i<2 else 'height',indices=[a,b],
              anchor=anchor['slot'],first=one['slot'],second=two['slot'],actual=diff,
              matched=one['available_match' if sensitivity else 'matched'] and two['available_match' if sensitivity else 'matched'],
              strict=one['available_strict' if sensitivity else 'strict'] and two['available_strict' if sensitivity else 'strict'],
              forecasts=forecasts))
    return out


def stats(records,mode,match,threshold):
    available=[v for v in records if v[match] and v['actual'] is not None]
    meaningful=[v for v in available if abs(v['actual'])>threshold]
    def hit(r,j):return signal(r['forecasts'][mode][j],threshold)==signal(r['actual'],threshold)
    by_seed=[]
    for j in range(3):
        cells=[]
        for g in range(6):
            cells.append(mean([abs(v['forecasts'][mode][j]-v['actual']) for v in available if v['draw']==g]))
        by_seed.append(dict(parent=cells,mae=mean(cells),correct=sum(hit(r,j) for r in meaningful),
                    band_correct=sum(hit(r,j) for r in available)))
    hits=mean([v['correct'] for v in by_seed])
    return dict(assigned=len(records),usable=len(available),material=len(meaningful),
                parents=len(set(r['draw'] for r in available)),mae=mean([k['mae'] for k in by_seed]),
                material_accuracy=hits/len(meaningful) if meaningful else None,assigned_accuracy=hits/len(records),
                seeds=by_seed)


def gains(a,b):
    valid=[k for k,x in enumerate(a['seeds'][0]['parent']) if x is not None]
    if not valid:return dict(positive=False)
    x=np.array([[z['parent'][k]-y['parent'][k] for k in valid]
                  for y,z in zip(a['seeds'],b['seeds'],strict=True)])
    means=x.mean(0)
    grid=np.indices((len(valid),)*len(valid)).reshape(len(valid),-1)
    boot=means[grid].mean(0)
    return dict(ids=valid,mean=float(means.mean()),interval=np.quantile(boot,[.025,.975]).tolist(),
        per_seed=x.mean(1).tolist(),parents=means.tolist(),better=int((means>0).sum()),worse=int((means<0).sum()),
        positive=bool((x.mean(1)>0).all() and (means>0).sum()>=4))


def endpoints(rows,stage,arm):
    errors={k:[] for k in ('midpoint_px','gap_mm','tip_mm','ticks','accepted_brier','unknown_brier',
                          'midpoint_brier','arrival_midpoint_from_entry')}
    events=[[],[]]
    durations=[]
    for row in rows:
        if stage not in row['stages']:continue
        episode=row['stages'][stage]
        actual=episode['measurement']
        future=row['forecasts'][stage]['seeds']
        idx=cfg()['actions'].index(row['goal']) if stage=='0' else 0
        g=row['draw']
        for seed in SEEDS:
            result=future[str(seed)]
            pred=result['arms'][arm][idx]
            def add(name,value):errors[name].append((g,value))
            for k,key in enumerate(('midpoint_px','gap_mm','tip_mm')):
                if actual[key] is not None:add(key,abs(pred[k]-actual[key]))
            add('ticks',abs(pred[3]-episode['ticks']))
            add('accepted_brier',(pred[4]-actual['accepted'])**2)
            add('unknown_brier',(pred[5]-actual['unresolved'])**2)
            if actual['visible']:
                category=sum(actual['midpoint_px']>=v for v in (432,528,624))
                add('midpoint_brier',sum((p-float(i==category))**2 for i,p in enumerate(pred[8:])))
            if '1' in row['stages']:
                y=row['stages']['1']['measurement']['midpoint_px']
                if y is not None:add('arrival_midpoint_from_entry',abs(pred[6]-y))
    return {k:dict(n=len(a)//3,mean=mean([mean([v for g,v in a if g==j]) for j in range(6)]))
            for k,a in errors.items()}


def event_scores(rows,stage):
    calls=[x for x in rows if stage in x['stages']]
    error=[[],[]]
    ticks=[]
    hidden=[]
    for r in calls:
        y=r['stages'][stage]
        idx=cfg()['actions'].index(r['goal']) if stage=='0' else 0
        for f in r['forecasts'][stage]['seeds'].values():
            ticks.append(f['ticks'][idx])
            if 'events' not in y:continue
            for k,(a,b) in enumerate(zip(y['events'],f['events'][idx],strict=True)):
                error[k].append((a,b))
            hidden.append(float(np.mean(abs(np.subtract(y['terminal'][:40],f['state'][idx][:40])))))
    return dict(calls=len(calls),mean_simulated=mean(ticks),max_simulated=max(ticks,default=0),
         terminal_hidden_mae=mean(hidden),events=[dict(observed=sum(a>0 for a,b in pairs)//3,
         availability_errors=sum((a>0)!=(b>0) for a,b in pairs),pairs=len(pairs),
         mae_ticks=mean([abs(a-b) for a,b in pairs if a and b]),
         within_four=mean([int(b>0 and abs(a-b)<=4) for a,b in pairs if a])) for pairs in error])


def verdict(rows):
    plan=cfg()
    check(len(rows)==len({r['slot'] for r in rows})==42,'Incomplete roster')
    effects={}
    for when in ('lift','arrival'):
        table=pair_table(rows,plan,when)
        result={}
        for match in ('matched','strict'):
            for kind in ('offset','height'):
                selected=[r for r in table if r['kind']==kind]
                metrics={k:stats(selected,k,match,plan['deadband_px']) for k in NAMES}
                comparisons={name:gains(metrics['combined'],metrics[name]) for name in NAMES if name!='combined'}
                result[f'{match}-{kind}']=dict(metrics=metrics,comparisons=comparisons)
        effects[when]=dict(contrasts=table,results=result)
    supplemental={}
    for when in ('lift','arrival'):
        tab=pair_table(rows,plan,when,True)
        supplemental[when]={k:{a:stats([x for x in tab if x['kind']==k],a,'matched',plan['deadband_px'])
                      for a in NAMES} for k in ('offset','height')}
    endpoint={s:{arm:endpoints(rows,s,arm) for arm in NAMES if not(s=='1' and arm=='shuffled')}
                 for s in ('0','1')}
    primary=effects['lift']['results']['matched-offset']
    coverage=primary['metrics']['combined']
    height=effects['lift']['results']['matched-height']['metrics']['combined']
    checks=dict(coverage=coverage['parents']==6 and coverage['usable']>=10,
         direction=coverage['assigned_accuracy']>=.75,
         rivals=all(primary['comparisons'][k]['positive'] for k in ('direct','command','blind','fast','slow','shuffled')),
         duration=endpoint['0']['combined']['ticks']['mean']<=endpoint['0']['direct']['ticks']['mean'])
    return dict(effects=effects,sensitivity_only=supplemental,endpoints=endpoint,events={s:event_scores(rows,s) for s in ('0','1')},
         checks=checks,incremental=all(checks.values()),height=bool(height['material']>=8 and
         height['material_accuracy']>=.75),assigned=len(rows),exits=dict(Counter(r['status'] for r in rows)),
         matched=sum(r['matched'] for r in rows),strict=sum(r['strict'] for r in rows),
         calls=sum(r['calls'] for r in rows),writes=sum(r['writes'] for r in rows),
         routing=False,task_credit=False,confirmation=False,promotion=False,external=False)


def compute():
    evidence=load(RAW)
    check(evidence['lock']==digest(BLIND) and evidence['models']==digest(LOCK),'Detached evidence')
    return dict(verdict(evidence['rows']),sensor_source=digest(RAW))


if __name__=='__main__':
    if sys.argv[1:]==['record']:publish(RESULT,compute())
    elif sys.argv[1:]==['verify']:check(serial(compute())==serial(load(RESULT)),'Changed readout')
    else:raise ValueError('Wrong command')
