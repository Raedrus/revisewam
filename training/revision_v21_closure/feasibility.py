"""Post-lock decomposition. These observations have no path back to any actor."""
import sys
from collections import Counter,defaultdict
from math import ceil
from statistics import median
from pathlib import Path
import cv2, numpy as np
from training.revision_v2.contracts import ROOT,check,load,digest,publish,verify
from training.revision_v2.replay import camera,unpack
from training.revision_v2.feedback import lift_ok
from training.revision_v21 import foreground, carry_fit, opening
from .compatibility import C,M,PLAN,bind
from .collect import AUTH,LEDGER,BASE
from .measure import PRED,FINAL,READER
from .nominal import SCOPE
from .switch import DIFF

PROTOCOL=ROOT/'plans/revision-v21-closure-feasibility.json'
FLOOR=ROOT/'plans/revision-v2-acquisition.json'
REG=M/'feasibility-authority.json'
DETAIL=M/'feasibility.json'

def register():
    check(not PRED.exists(),'Already locked')
    bind(REG,[C/'feasibility.py',PROTOCOL,FLOOR,AUTH,READER],confirmation=False,training=False)

def reason(t):
    h=t['checked']
    if h['accepted'] is True:return 'admitted'
    if h['accepted'] is False:return 'negative'
    v,w=h['view_status']
    if v!='clear':return 'wrist_'+v
    if w!='clear':return 'workspace_'+w
    if h['before_projection'] is True:return 'workspace_veto'
    return 'uncertain_or_unsupported'

def timing(rows):
    tests=[r for r in rows if r.get('early_call')]
    ok=[r for r in tests if r['early_valid'] is True]
    strong=[r for r in ok if not r['motor_veto'] and not r['same_target']]
    def describe(k):
        x=[r[k] for r in strong if r[k] is not None]
        return [min(x),median(x),max(x)] if x else []
    return dict(starts=len(rows),interior_seen=sum(r['tested']>0 for r in rows),
         early=len(tests),wrong=sum(r['early_valid'] is False for r in tests),
         unknown=sum(r['early_valid'] is None for r in tests),valid=len(ok),
         distinct=len(strong),parents=len({r['group'] for r in strong}),
         later_accepted=sum(r['call'] is True for r in strong),
         ticks_to_end=describe('ticks_to_end'),tip_mm=describe('tip_mm'),arm_mrad=describe('arm_mrad'))

def distribution(rows,threshold):
    n=sum(r['lifted'] for r in rows)
    accepted=sum(r['call'] is True for r in rows)
    g=defaultdict(list)
    for r in rows:
        g[r['group'],r['layout']].append(r)
    menus=[]
    for (parent,layout),rs in g.items():
        valid=[r['goal'] for r in rs if r['call'] is True and r['valid'] is True]
        menus.append(dict(group=parent,layout=layout,all=len(rs),eligible=sorted(valid),
            center_blocked=all(r['call'] is not True for r in rs if r['goal']==[0,13])))
    return dict(assigned=len(rows),lifted=n,arrived=sum(r['arrived'] for r in rows),accepted=accepted,
        authorizations_needed=ceil(n*threshold),shortfall=max(0,ceil(n*threshold)-accepted),
        status=dict(Counter(r['status'] for r in rows)),mechanism=dict(Counter(r['reason'] for r in rows)),
        reference=dict(Counter(r['ref_reason'] for r in rows)),visible_lift_blocked_later=sum(
            r['lift_view']=='clear' and r['reason']=='wrist_housing' for r in rows),
        housing_both=sum(r['lift_view']=='housing' and r['reason']=='wrist_housing' for r in rows),
        timing=timing(rows),menus=menus)

def run():
    verify(ROOT,load(REG)['sources'])
    auth=load(SCOPE)
    check(auth['verification']==digest(FINAL) and not auth['allow_archives'],'Missing scope')
    out=load(FINAL)
    fit=load(opening.FIT)
    check(out['locked']==digest(PRED) and out['commands']==digest(DIFF),'Revised call')
    terminal={t['id']:t for t in out['rows']}
    e={t['id']:t for t in out['early']}
    act={t['id']:t for t in load(DIFF)['rows']}
    pred=load(PRED)
    data={r['id']:r for r in pred['attempts']}
    scans={r['id']:r['calls'] for r in pred['scans']}
    enriched=[]
    for job in load(LEDGER)['rows']:
        i=job['slot']
        a=data[i]
        f=BASE/'slots'/i
        check(digest(f/'seal.json')==a['seal'],'Changed exposure')
        t=terminal.get(i)
        info=load(f/'outcome.json')
        m=unpack(f/'motion.npz')
        b=info['boundaries']
        lift=b.get('lift')
        lifted=False
        state=None
        if lift is not None:
            h=m['q'][lift-4:lift+1]
            lifted=bool(lift_ok(h[-1]))
            wr=camera(f/'lift-wrist.png')
            ws=camera(f/'lift-workspace.png')
            state=foreground.crop_pair(wr,ws,h)[1][0].state
            delta=float(carry_fit.design(wr)@fit['delta_mm']['conditioned'])
            check(abs(delta-info['correction_mm'])<1e-6 and (abs(delta)>12)==(a['status']=='abstain'),
                  'Adjustment limit drift')
        row=dict(id=i,layout=job['layout'],group=job['group'],goal=job['goal'],mode=job['mode'],
             lifted=lifted,lift_view=state,arrived=t is not None,call=t['checked']['accepted'] if t else None,
             status=a['status'],reason=reason(t) if t else a['status'],ref_reason=t['reason'] if t else 'no_arrival',
             valid=t['valid'] if t else None,early_call=i in e,
             tested=sum(y['tick']<a['issued'] for y in scans[i]))
        if i in e:
            r=e[i]
            row.update(early_valid=r['valid'],motor_veto=act[i]['motor_veto'],same_target=act[i]['same_target'],
                ticks_to_end=b['arrival']-r['tick'] if 'arrival' in b else None,
                tip_mm=act[i]['tip_distance_mm'],arm_mrad=act[i]['max_arm_mrad'])
        enriched.append(row)
    threshold=load(FLOOR)['qualification']['min_arrival_given_lift']
    summary={k:distribution([r for r in enriched if r['mode']==k],threshold) for k in ('free','flat2')}
    publish(DETAIL,dict(authority=digest(REG),decision=digest(FINAL),scope=digest(SCOPE),rows=enriched,
           by_family=summary,threshold=threshold,timing=timing(enriched)))
    for k,s in summary.items():
        print(k,{a:b for a,b in s.items() if a!='menus'})
    print('All interior checks',timing(enriched))

if __name__=='__main__':
    cv2.setNumThreads(1)
    {'register':register,'read':run}[sys.argv[1]]()
