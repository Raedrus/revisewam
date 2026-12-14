"""Paired, whole-parent comparisons. Only accessible after both locks and optical review."""
from collections import Counter,defaultdict
from itertools import product
from pathlib import Path
from math import dist
from statistics import mean,median
import time
import numpy as np
from training.revision_v2.contracts import digest,load,check,publish
from training.revision_v21 import hold_reference as aux, stereo
from training.revision_v21.geometry import Unseen
from .common import R,parents
from . import optics
from .readback import VERDICT,MOTOR,ENVELOPE,packet,scope
from .views import MODES

REPORT=R/'decision.json'
MOTORS=('arrival','conditioned','local')
HEADS=('partial','full','H2')

def mean_or_none(xs):
    return float(mean(xs)) if xs else None

def interval(values):
    # Exact percentile distribution of re-sampling whole paired groups.
    if not values:return None
    n=len(values)
    count=Counter({0:1})
    for _ in range(n):
        c=Counter()
        for s,k in count.items():
            for v in values:c[s+v]+=k
        count=c
    def quantile(q):
        total=0
        for val,num in sorted(count.items()):
            total+=num
            if total>=q*n**n:return val/(n*7)
    return [quantile(.025),quantile(.975)]

def pairs(triples,other):
    gain=loss=unknown=matched=0
    by_parent=Counter()
    for t in triples:
        control=t[other]
        new=t['local']
        if not control['matched'] or not new['matched']:
            unknown+=int(control['valid'] is True)
            continue
        matched+=1
        delta=int(new['valid'] is True)-int(control['valid'] is True)
        gain+=int(delta>0)
        loss+=int(delta<0)
        by_parent[new['group']]+=delta
    return dict(gains=gain,losses=loss,paired=matched,unmatched_protected=unknown,
                change_by_group=dict(by_parent),
                interval=interval(list(by_parent.values())) if matched==len(triples)==len(by_parent)*7 else None)

def motor_summary(triples):
    stats={}
    for name in MOTORS:
        arm=[t[name] for t in triples]
        stats[name]=dict(n=len(arm),range_stop=sum(r['status']=='abstain' for r in arm),
            reached=sum(r['reached'] for r in arm),valid=sum(r['valid'] is True for r in arm),
            invalid=sum(r['valid'] is False for r in arm),unknown=sum(r['reached'] and r['valid'] is None for r in arm),
            pre_observed=sum('before' in r for r in arm),
            allowed_place_prefix=sum(r['approvals'] is True for r in arm),
            legacy_request=sum(r['request'] for r in arm))
    common={}
    for point in ('arrival','before'):
        same=[t for t in triples if all(r['matched'] and point in r for r in t.values())]
        common[point]=dict(n=len(same),parents=len({t['local']['group'] for t in same}),
                           mae={name:mean_or_none([abs(t[name][point]) for t in same]) for name in MOTORS})
    return dict(arms=stats,common=common,pairs={v:pairs(triples,v) for v in MOTORS[:2]})

def motor(records):
    menus=defaultdict(dict)
    for r in records:
        menus[r['match']][r['variant']]=r
    all_groups=list(menus.values())
    check(len(records)==168 and len(menus)==56 and all(set(t)==set(MOTORS) for t in all_groups),'Wrong cohort')
    select=lambda predicate:[t for t in all_groups if predicate(t['local'])]
    totals={'all':motor_summary(all_groups)}
    for family in ('free','flat2'):
        for side in ('both','IO','OI'):
            totals[family+'_'+side]=motor_summary(select(lambda z:z['mode']==family and side in ('both',z['layout'])))
    totals['center']=motor_summary(select(lambda z:z['goal']==[0,13]))
    allarms=totals['all']['arms']
    match=totals['all']['pairs']['conditioned']
    tests=dict(range_recovery=allarms['local']['range_stop']<allarms['conditioned']['range_stop'],
         all_matched=match['paired']==56 and totals['all']['pairs']['arrival']['paired']==56)
    for side in ('IO','OI'):
        pair=totals['flat2_'+side]['pairs']['conditioned']
        tests['gain_'+side]=pair['gains']>pair['losses']
        tests['pre_coverage_'+side]=totals['flat2_'+side]['common']['before']['n']>=2
    for name in ('center','free_both'):
        t=totals[name]['pairs']['conditioned']
        tests['retain_'+name]=t['losses']==t['unmatched_protected']==0
    maes=totals['flat2_both']['common']['before']['mae']
    tests['pre_error']=maes['local'] is not None and maes['local']<=maes['conditioned'] and maes['local']<maes['arrival']
    return dict(totals=totals,tests=tests,passed=all(tests.values()))

def project(z,q,obs):
    uv=aux.project(stereo.space(q,np.asarray(z)),aux.oblique_camera())
    delta=aux.outline(uv)-obs
    coverage=float(np.mean(abs(delta)<3.5))
    outside=float(np.quantile(np.maximum(-delta,0.),.95))
    return dict(coverage=coverage,outside_px=outside,consistent=coverage>=.32 and outside<=4.)

def transfer(views):
    clipped=[r for r in views if r['reason']=='housing_clip']
    results=[]
    for r in clipped:
        w,s,h,extra=packet(dict(id=r['id'],seal=r['seal']),True)
        rec=dict(id=r['id'],layout=r['layout'])
        try:observed=aux.outline(aux.visible_hull(extra))
        except Unseen:
            results.append(rec)
            continue
        for name in ('partial','full'):
            z=r['cases']['untouched'][name]
            if 'parameters' not in z:continue
            p=z['parameters']
            rec[name]=dict(**project(p,h[-1],observed),donors=[])
            for other in clipped:
                if other['layout']!=r['layout'] or other['group']==r['group']:continue
                donor=other['cases']['untouched'][name]
                if 'center' in donor:
                    rec[name]['donors'].append(project(donor['center']+p[3:],h[-1],observed)['consistent'])
        results.append(rec)
    summary={}
    for name in ('partial','full'):
        a=[x[name] for x in results if name in x]
        common=[z for z in a if z['donors']]
        summary[name]=dict(total=len(clipped),projected=len(a),consistent=sum(z['consistent'] for z in a),
           with_donors=len(common),paired_consistency=mean_or_none([z['consistent'] for z in common]),
           donor_consistency=mean_or_none([mean(z['donors']) for z in common]))
    return dict(rows=results,summary=summary)

def optical_score(views):
    stats={}
    for mode in MODES:
        panel=[r for r in views if mode in r['cases']]
        measured=[r for r in panel if r['pose'] is not None]
        s=stats[mode]=dict(n=len(panel),reference=len(measured),parents=len({r['group'] for r in measured}))
        for name in HEADS:
            def arm(r):return r['cases'][mode][name]
            def issued(r):return arm(r)['accepted'] is not None
            errors=[dist(r['pose']['centre_mm'],arm(r)['centre_mm' if name=='H2' else 'center'])
                    for r in measured if issued(r)]
            s[name]=dict(decisions=sum(issued(r) for r in panel),accept=sum(arm(r)['accepted'] is True for r in panel),
                known_decisions=len(errors),within=sum(v<=3. for v in errors),median=median(errors) if errors else None,
                valid_accept=sum(r['valid'] is True and arm(r)['accepted'] is True for r in panel),
                false_accept=sum(r['valid'] is False and arm(r)['accepted'] is True for r in panel),
                unverified_accept=sum(r['valid'] is None and arm(r)['accepted'] is True for r in panel))
    tests=dict(no_false=all(stats[k]['partial']['false_accept']==0 for k in MODES),
          no_blackout=stats['blackout']['partial']['accept']==0,
          clean_retention=stats['untouched']['partial']['valid_accept']>=stats['untouched']['H2']['valid_accept'])
    for mode in ('cover20','cover35'):
        tests[mode]=stats[mode]['partial']['within']>max(stats[mode][k]['within'] for k in ('full','H2'))
    return dict(stats=stats,tests=tests,passed=all(tests.values()))

def run():
    jobs,_=scope()
    verdict=load(VERDICT)
    check(verdict['motor']==digest(MOTOR) and verdict['optics']==digest(optics.PRED) and
          verdict['closed_ns']>max(load(x)['locked_ns'] for x in (MOTOR,optics.PRED)),'Open calls')
    ref={r['id']:r for r in verdict['rows']}
    assignments={r['slot']:r for r in jobs}
    recorded=load(MOTOR)['rows']
    check(set(ref)=={r['id'] for r in recorded if r['reached']},'Missing optical read')
    annotated=[]
    for r in recorded:
        i=r['id']
        check(not r['reached'] or ref[i]['seal']==r['seal'],'Detached grade')
        annotated.append(dict(**r,**{k:assignments[i][k] for k in ('layout','mode','goal','variant','match','group')},
                        valid=ref[i]['valid'] if i in ref else None))
    views=[dict(**r,**{k:ref[r['id']][k] for k in ('reason','pose','valid')},
                layout=assignments[r['id']]['layout'],group=assignments[r['id']]['group'])
           for r in load(optics.PRED)['rows'] if r['id'] in ref]
    a=motor(annotated)
    b=optical_score(views)
    projection=transfer(views)
    publish(REPORT,dict(authority=digest(ENVELOPE),source=digest(VERDICT),motor=a,hand=b,transfer=projection,
          closed_ns=time.time_ns(),deployment=False,confirmation=False,router=False))
    print('CARRY',a['tests'])
    print('Optical',b['tests'])
    print(projection['summary'])

if __name__=='__main__':run()
