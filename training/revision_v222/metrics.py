"""Descriptive parent-weighted exports from the locked comparison, no training imports."""
from pathlib import Path
from collections import Counter
import csv
import io
import json
import statistics
from training.revision_v2.contracts import ROOT,load,publish,check,digest

P=ROOT/'reports/revision-v222-20261215'
PLAN=ROOT/'plans/revision-v222-dynamics.json'
TABLE=P/'motion.csv'
PAIRED=P/'paired.csv'


def values(block,arm):
    o=block['arms'][arm]
    n=block['windows']
    r=block['refreshed']
    check(0<r<n,'Missing exposure group')
    return dict(**{f'tick_{k}':x/n for k,x in zip((1,2,3,6,9),o['through'],strict=True)},
        second_cached=o['cached']/(n-r),second_refresh=o['on_refresh']/r,
        arm_mrad=o['arm_mrad'],finger_mm=o['finger_mm'])


def average(data):
    return {k:statistics.mean(row[k] for row in data) for k in data[0]}


def records():
    plan=load(PLAN)
    summary=load(P/'comparison.json')
    out=[]
    pairs=[]
    for skill,meta in summary['results'].items():
        path=P/(skill.lower()+'-windows.json')
        check(digest(path)==meta['evidence'],'Wrong window source')
        data=load(path)['result']
        v=data['overall']
        for name in plan['branches']:
            keys=[name] if name in v['arms'] else [f'{name}-{s}' for s in plan['seeds']]
            stack=[]
            for k in keys:
                cols=[values(data['parents'][str(i)],k) for i in plan['diagnostic']]
                seed=k.split('-')[-1] if len(keys)>1 else 'fixed'
                for i,cell in zip(plan['diagnostic'],cols,strict=True):
                    out.append(dict(skill=skill,arm=name,seed=seed,parent=str(i),**cell))
                stack.append(average(cols))
                out.append(dict(skill=skill,arm=name,seed=seed,parent='mean',**stack[-1]))
            out.append(dict(skill=skill,arm=name,seed='aggregate',parent='mean',**average(stack)))
        for name,c in data['contrasts'].items():
            for seed,cells in c['rows'].items():
                for draw,row in cells.items():
                    pairs.append(dict(skill=skill,reference=name,seed=seed,parent=draw,**row))
    return out,pairs


def render(rows):
    s=io.StringIO()
    table=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    table.writeheader()
    table.writerows(rows)
    return s.getvalue().encode()


def overview():
    rows,_=records()
    return {(r['skill'],r['arm']):r for r in rows if r['seed']=='aggregate'}


if __name__=='__main__':
    for path,data in zip((TABLE,PAIRED),records(),strict=True):publish(path,render(data))
