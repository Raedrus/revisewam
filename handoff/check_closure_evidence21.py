"""Independent checks of the operating scope and post-lock diagnostic claims."""
from collections import Counter
from math import isclose,ceil
from statistics import median
from pathlib import Path
import argparse
if __package__:
    from .check_closure21 import read,load,report,need,sha,bound,M,N,ROOT,assignments,archive,lock,result,lineage,sources
else:
    from check_closure21 import read,load,report,need,sha,bound,M,N,ROOT,assignments,archive,lock,result,lineage,sources

def keyed(xs):
    table={r['id']:r for r in xs}
    need(len(xs)==len(table),'Duplicate id')
    return table

def verify(local):
    sources(local)
    table=lineage()
    archive(table,local)
    jobs=assignments(table)
    t,e=lock(jobs,local)
    eligible=result(jobs,t,e,local)
    for name in ('A3-protocol','feasibility-authority','range-authority'):
        x=read(name)
        for k,h in x['sources'].items():
            need(ROOT in (ROOT/k).resolve().parents and sha(ROOT/k)==h,'Broken registration '+k)
        need(x['confirmation'] is False,'Wrong scope')
    s=read('A3-scope')
    bound(s,'protocol','A3-protocol')
    bound(s,'verification','A2-decision')
    need(read('feasibility-authority')['registered_ns']<read('A2-predictions')['locked_ns'] and
         read('A3-protocol')['registered_ns']<read('A2-decision')['decided_ns']<
         read('range-authority')['registered_ns']<read('range-diagnosis')['closed_ns'],'Timing drift')
    need(s['eligible']==eligible==[] and s['n']==0 and s['schedule'] is None and
         not (M/'A3-assignments.json').exists() and not any(s[k] for k in
         ('allow_archives','allow_live_switch','independent_control_enrollment','confirmation')),'Unexpected release')
    d=read('feasibility')
    bound(d,'authority','feasibility-authority')
    bound(d,'decision','A2-decision')
    bound(d,'scope','A3-scope')
    q=read('range-diagnosis')
    bound(q,'authority','range-authority')
    points=keyed(q['rows'])
    a=keyed(read('A2-predictions')['attempts'])
    rows=keyed(d['rows'])
    first=keyed(read('B2-command-replay')['rows'])
    ref=keyed(read('A2-decision')['rows'])
    early=keyed(read('A2-decision')['early'])
    need(set(points)==set(a)==set(rows)==set(jobs),'Wrong eligibility cohort')
    w=report('opening-fit')['delta_mm']
    clouds={k:[r['x'] for r in report(f)['rows'] if r.get('error_mm') is not None and r.get('x')]
            for k,f in [('arrival','carry-fit'),('opening','opening-fit')]}
    for i,j in jobs.items():
        u,r=points[i],rows[i]
        need(all(j[k]==r[k] for k in ('layout','mode','goal','group')) and u['goal']==r['goal'] and
             u['mode']==r['mode'] and u['seal']==a[i]['seal'] and r['status']==a[i]['status'],'Record lineage')
        for variant,weights in w.items():
            delta=sum(x*y for x,y in zip(weights,u['x'],strict=True))
            need(isclose(delta,u['offsets'][variant],abs_tol=1e-9) and u['over'][variant]==(abs(delta)>12.),
                 'Counterfactual guard drift')
        for name,cloud in clouds.items():
            inside=all(min(col)<=x<=max(col) for col,x in zip(zip(*cloud),u['x'],strict=True))
            need(inside==u[name]['box'],'Practice bounds')
        need(isclose(u['offsets']['conditioned'],a[i]['correction'],abs_tol=1e-8)
             and u['over']['conditioned']==(a[i]['status']=='abstain'),'Actual adjustment changed')
        need(r['early_call']==(i in e) and r['arrived']==(i in t),'Timing mismatch')
        if i in t:
            need(r['valid']==ref[i]['valid'] and r['call']==ref[i]['checked']['accepted'],'Admission mismatch')
        if i in e:
            need(r['ticks_to_end']==a[i]['arrival']-e[i]['tick'] and r['early_valid']==early[i]['valid']
                 and r['tip_mm']==first[i]['tip_distance_mm'] and r['same_target']==first[i]['same_target']
                 and r['motor_veto']==first[i]['motor_veto'],'Switch evidence drift')
    for mode in ('free','flat2'):
        ids=[i for i,j in jobs.items() if j['mode']==mode]
        actual=sum(i in t and t[i]['checked']['accepted'] is True for i in ids)
        stats=d['by_family'][mode]
        need(stats['accepted']==actual and stats['assigned']==len(ids)==56 and stats['lifted']==56 and
             stats['shortfall']==max(0,ceil(56*.75)-actual),'Denominator mismatch')
        need(q['summary'][mode]['over']=={k:sum(points[i]['over'][k] for i in ids) for k in w},
             'Changed refusal totals')
        print(mode,'proceed',actual,'over 12 mm',q['summary'][mode]['over'])
    candidates=[i for i in e if early[i]['valid'] is True and not first[i]['motor_veto'] and not first[i]['same_target']]
    need(d['timing']['distinct']==len(candidates) and
         d['timing']['ticks_to_end'][1]==median(rows[i]['ticks_to_end'] for i in candidates),'Switch count')
    print('Issued',sum(x['issued'] for x in a.values()),'distinct offline options',len(candidates))
    print('No enrollment beyond A2. Phase E sealed.')

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--local',action='store_true')
    verify(cli.parse_args().local)
