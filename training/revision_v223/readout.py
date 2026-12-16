"""Post-lock summaries. The logged warning sensitivity never changes the primary roster."""
import csv
import io
from collections import Counter
from statistics import mean
from pathlib import Path
from training.revision_v2.contracts import ROOT,check,load,digest,publish,serial

P=ROOT/'reports/revision-v223-20261215'
Z=ROOT/'outputs/revision-v223-20261215'
PLAN=ROOT/'plans/revision-v223-exposure.json'
REPORT=P/'rates.csv'
RENDER=P/'capture-audit.json'
DIFFERENCES=P/'paired.csv'
SEQ=(1,2,3,6,9)


def warning_audit():
    rows=load(P/'validation-packets.json')['rows']
    lines=(Z/'logs/acquire.log').read_text(errors='replace').splitlines()
    counts=Counter()
    completed=0
    for line in lines:
        if line.startswith('SIGNED '):
            completed+=1
            check(line.split()==['SIGNED',str(completed),'28'],'Wrong logged ordering')
        if 'OgnSdOnNewFrame' in line and 'discarded' in line:counts[completed]+=1
    check(completed==len(rows)==28 and all(i<28 for i in counts),'Incomplete warnings')
    records=[]
    for i,r in enumerate(rows):
        repeats=sum(r['consecutive_equal'].values())
        if counts[i] or repeats:
            records.append(dict(index=i+1,slot=r['slot'],group=r['draw'],warnings=counts[i],
                                repeats=r['consecutive_equal']))
    return dict(episodes=len(rows),alerts=records,log=digest(Z/'logs/acquire.log'),
        calls=sum(r['calls'] for r in rows),writes=sum(r['writes'] for r in rows),
        captures=sum(r['frames'] for r in rows),exits=dict(Counter(r['status'] for r in rows)),
        rule='Align warnings to intervals between signed completions. This cannot prove exact capture timing.',
        primary_removed=0,post_hoc=True)


def aggregate(units):
    n=sum(x['n'] for x in units)
    nf=sum(x['refresh'] for x in units)
    check(0<nf<n,'No camera contrast')
    return dict(n=n,refresh=nf,
        through=[sum(x['through'][k] for x in units) for k in range(5)],
        cached_ok=sum(x['cached_ok'] for x in units),refresh_ok=sum(x['refresh_ok'] for x in units),
        mae=sum(x['mae']*x['refresh'] for x in units)/nf)


def metric(cell):
    return dict(**{f'tick_{t}':k/cell['n'] for t,k in zip(SEQ,cell['through'],strict=True)},
        refreshed=cell['refresh_ok']/cell['refresh'],cached=cell['cached_ok']/(cell['n']-cell['refresh']),
        feature_mae=cell['mae'])


def average(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]}


def rates(audit):
    cfg=load(PLAN)
    index=load(P/'validation-packets.json')['rows']
    removed={r['slot'] for r in audit['alerts']}
    scores=load(P/'comparison.json')
    rows=[]
    contrasts=[]
    for skill,meta in scores['results'].items():
        path=P/(skill+'.json')
        check(digest(path)==meta['evidence'],'Detached readout')
        data=load(path)['result']
        for name,refs in data['comparisons'].items():
            for ref,value in refs.items():
                for seed,groups in value['rows'].items():
                    for group,v in groups.items():
                        contrasts.append(dict(skill=skill,mode=name,reference=ref,seed=seed,group=group,**v))
        for scope,exclude in [('all',set()),('sensitivity',removed)]:
            for mode in cfg['variants']:
                pooled=[]
                ranks=[]
                for seed in cfg['seeds']:
                    item=data['table'][f'{mode}-{seed}']
                    block=[]
                    for j in range(4):
                        cell=aggregate([item['slots'][r['slot']] for r in index if r['slot'] not in exclude
                                        and r['draw']==j and r['slot'] in item['slots']])
                        if scope=='all':
                            original=item['parents'][str(j)]
                            check(all(original[k]==v if k!='mae' else abs(original[k]-v)<1e-10
                                      for k,v in cell.items()),'Parent and episode drift')
                        block.append(metric(cell))
                    value=average(block)
                    pooled.append(value)
                    rank=item['rank'] if scope=='all' else None
                    if rank is not None:ranks.append(rank)
                    rows.append(dict(skill=skill,scope=scope,mode=mode,seed=seed,**value,rank=rank))
                rows.append(dict(skill=skill,scope=scope,mode=mode,seed='mean',**average(pooled),
                                 rank=mean(ranks) if ranks else None))
    return rows,contrasts


def encode(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue().encode()


def summary():
    return {(r['scope'],r['skill'],r['mode']):r for r in rates(load(RENDER))[0] if r['seed']=='mean'}


if __name__=='__main__':
    audit=warning_audit()
    records,pairs=rates(audit)
    publish(RENDER,audit)
    publish(REPORT,encode(records))
    publish(DIFFERENCES,encode(pairs))
    for row in records:
        if row['seed']=='mean':
            print(row['scope'],row['skill'],row['mode'],
                 *[round(row[k]*100,3) for k in ('refreshed','tick_2','tick_3','tick_6','tick_9')])
