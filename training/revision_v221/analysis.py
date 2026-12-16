"""Pure, finite-screen statistics. No acquisition, fitting, simulator or score access."""
from collections import Counter,defaultdict
from itertools import combinations
import numpy as np
from training.revision_v22 import opportunity,entry_audit
from training.revision_v22.contracts import check
from training.revision_v22.opportunity import SEVEN

LAYOUTS=('IO','OI')


def population(rows):
    check(len(rows)==len({r['slot'] for r in rows})==112,'Wrong denominator')
    groups=defaultdict(list)
    parents=set()
    for r in rows:
        groups[r['group'],r['layout']].append(r)
        parents.add(r['group'])
    check(len(parents)==4 and set(groups)=={(g,l) for g in parents for l in LAYOUTS},'Incomplete crossing')
    check(len({r['match'] for r in rows})==8,'Mixed matches')
    for items in groups.values():
        check(len({r['match'] for r in items})==1 and len(items)==14 and
              {(tuple(r['goal']),r['repeat']) for r in items}=={(a,i) for a in SEVEN for i in range(2)},
              'Unbalanced menu')
    return groups


def matching(rows,limits):
    flags={}
    for items in population(rows).values():
        reference=items[0]['reset']
        for r in items:
            flags[r['slot']]=dict(reference=items[0]['slot'],
                matched=entry_audit.compatible(reference,r['reset'],limits),
                strict=all(entry_audit.compatible(b['reset'],r['reset'],limits) for b in items))
    return flags


def visibility(rows,images):
    """Compare variability on the actual 128px rack crop, in 8-bit pixel units."""
    groups=population(rows)
    check(set(images)=={r['slot'] for r in rows},'Missing rack images')
    out={}
    def distance(a,b):
        x,y=images[a['slot']],images[b['slot']]
        check(x.shape==y.shape==(128,128,3) and x.dtype==y.dtype==np.uint8,'Rack crop')
        return float(np.sqrt(np.mean(np.square(x.astype(np.float64)-y))))
    for g in sorted({r['group'] for r in rows}):
        a,b=[groups[g,l] for l in LAYOUTS]
        intra=[distance(x,y) for batch in (a,b) for x,y in combinations(batch,2)]
        inter=[distance(x,y) for x in a for y in b]
        out[g]=dict(within=float(np.median(intra)),between=float(np.median(inter)),
                    max_within=max(intra),min_between=min(inter))
    return out


def as_trial(r,match):
    return opportunity.Trial(r['slot'],r['group'],r['layout'],r['match'],r['repeat'],tuple(r['goal']),
                             r['win'],r['clear_miss'],True,r[match])


def screen(rows,match='matched'):
    population(rows)
    return opportunity.screen([r['slot'] for r in rows],[as_trial(r,match) for r in rows],SEVEN)


def layout_diagnostic(rows):
    """Descriptive held-parent lookup by experimental stratum, never a robot input."""
    groups=population(rows)
    folds=[]
    for (g,l),held in groups.items():
        train=[r for r in rows if r['layout']==l and r['group']!=g]
        counts=[sum(r['win'] is True and tuple(r['goal'])==a for r in train) for a in SEVEN]
        winner=SEVEN[int(np.argmax(counts))]
        score=sum(r['win'] is True and tuple(r['goal'])==winner for r in held)
        folds.append(dict(parent=g,layout=l,intent=list(winner),confirmed=score))
    return dict(folds=folds,wins=sum(r['confirmed'] for r in folds),n=2*len(folds))


def statistics(rows):
    groups=population(rows)
    tally={}
    for layout in LAYOUTS:
        sample=[r for r in rows if r['layout']==layout]
        tally[layout]={}
        for goal in SEVEN:
            xs=[r for r in sample if tuple(r['goal'])==goal]
            tally[layout][str(goal)]=dict(n=len(xs),wins=sum(x['win'] is True for x in xs),
                 unknown=sum(x['win'] is None for x in xs),clear_misses=sum(x['clear_miss'] for x in xs),
                 complete_pairs=sum(all(x['win'] is True for x in batch if tuple(x['goal'])==goal)
                     for (g,l),batch in groups.items() if l==layout))
    return dict(primary=screen(rows),strict=screen(rows,'strict'),by_layout=tally,
             layout_lookup=layout_diagnostic(rows),matched=sum(r['matched'] for r in rows),
             strict_matched=sum(r['strict'] for r in rows),wins=sum(r['win'] is True for r in rows),
             unknown=sum(r['win'] is None for r in rows))


def sensor_summary(rows,contrast,c):
    result=statistics(rows)
    coverage={}
    for l in LAYOUTS:
        batch=[r for r in rows if r['layout']==l]
        shots=[r for r in batch if r['clear']]
        known=[r for r in shots if r['rgb']!='u']
        check(all(r['clear_miss']==(r['clear'] and r['rgb']=='m') for r in batch),'Review mask drift')
        coverage[l]=dict(assigned=len(batch),eligible=len(shots),known=len(known),
            known_fraction=len(known)/len(shots) if shots else 0.,
            seats=sum(r['win'] is True for r in batch),clear_misses=sum(r['clear_miss'] for r in batch),
            exits=dict(Counter(r['status'] for r in batch)))
    p=result['primary']
    checks=dict(reciprocal=p['has_opportunity'],margin=p['adverse_headroom']>=c['min_adverse_headroom'],
        visible=len(contrast)==4 and all(v['between']>v['within'] for v in contrast.values()),
        coverage=all(v['known_fraction']>=c['min_coverage'] for v in coverage.values()),
        both_classes=all(min(v['seats'],v['clear_misses'])>=c['min_per_class'] for v in coverage.values()))
    result.update(coverage=coverage,contrast=contrast,checks=checks,sensor_pass=all(checks.values()),
       calls=sum(r['calls'] for r in rows),writes=sum(r['written'] for r in rows),
       skills={k:sum(r[k] for r in rows) for k in ('grasp','carry','place','hold')},
       event_counts={k:sum(r['events'][k]['value'] is True for r in rows) for k in 'LCADOHWSY'})
    check(result['writes']==sum(result['skills'].values()),'Uncounted write')
    return result
