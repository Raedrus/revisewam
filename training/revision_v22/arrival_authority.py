"""Read-only reach of the calibrated local CARRY map. No rollout, target or routing change."""
from collections import Counter
import sys
import numpy as np
from training.revision_v2.feedback import lift_ok
from training.revision_v2.replay import camera,unpack
from . import arrival_decomposition as observed,carry_adapter as limits,fit_identified as fit
from .contracts import HERE,ROOT,check,hashes,verify,load,digest,publish

t=observed.t
RESULT=observed.REPORT/'authority-audit.json'


def bound(gain,radii):
    """Support function of the calibrated two-axis diamond, ignoring other constraints."""
    check(gain.shape==(2,) and np.isfinite(gain).all() and radii and
          all(0<=r<=3 for r in radii),'Uncalibrated reach')
    return float(np.max(np.abs(gain)*limits.UNITS)),float(10-min(radii))


def before(prediction,gain,maximum,budget):
    request=np.asarray(prediction['extra'])
    prior=float(prediction['prediction'][0])
    check(request.shape==(2,) and (abs(request)/limits.UNITS).sum()<=1.+1.e-8 and
          np.isfinite(prior),'Outside inherited support')
    effect=float(gain@request)
    optimistic=max(0.,abs(prior)-maximum)
    check(abs(effect)<=maximum+1e-8 and optimistic<=abs(prior+effect)+1e-8,'Bound drift')
    return dict(uncorrected=prior,correction=effect,expected=prior+effect,
                optimistic=optimistic,insufficient=optimistic>budget)


def assess():
    verify(ROOT,load(observed.RESULT)['sources'])
    book=t.ledger.authorize(t.CYCLE,t.previous(),use='screen')
    calibration=load(t.roll.calibrate.RESULT)['radius']
    radii=[r['radius'] for r in calibration.values() if r['eligible']]
    params=load(t.roll.WEIGHTS)
    gain=np.asarray(params['coefficient'])[-2:,0]
    check(load(fit.VERDICT)['model']==digest(t.roll.WEIGHTS) and
          np.array_equal(gain,load(fit.VERDICT)['response'][0]),'Different local response')
    maximum,budget=bound(gain,radii)
    rows=[]
    # Use the same isolated lift worker. Never provide an arrival estimate,
    # grasp identity, evaluator, setup or future command to this computation.
    with t.roll.instruments.isolated(motor=params,calibration=calibration) as model:
        for slot,assignment in book.slots.items():
            folder=t.STORE/slot
            check(assignment.role=='actor_valid' and digest(folder/'seal.json')==book.sources[slot].payload,
                  'Wrong archive')
            info=load(folder/'outcome.json')
            m=unpack(folder/'motion.npz')
            step=info['boundaries'].get('lift')
            item=dict(slot=slot)
            if step is None or not lift_ok(m['q'][step]):
                rows.append(dict(item,reason='no_lift'))
                continue
            guess=model('lift',camera(folder/'lift-wrist.png'),camera(folder/'lift-workspace.png'),
                        m['q'][step-4:step+1])['both']
            check(guess==info['adapter'],'Different prediction at lift')
            if 'reason' in guess:
                rows.append(dict(item,reason=guess['reason']))
                continue
            estimate=before(guess,gain,maximum,budget)
            rows.append(dict(item,**estimate,reason='measured' if np.any(m['stage']==1) else 'not_executed'))
    outcomes={v['slot']:v for v in load(observed.RESULT)['rows']}
    check(set(outcomes)==set(book.slots)=={r['slot'] for r in rows},'Missing assignment')
    for r in rows:
        y=outcomes[r['slot']]
        r.update(goal=y['goal'],group=y['group'],admitted=y['entered'])
        if 'norm' in y:
            check(r['reason']=='measured','Observed endpoint before CARRY')
            r.update(x_mm=y['arrival'][0],absolute_error=abs(y['arrival'][0]-r['expected']))
    stats={}
    for g in t.PANEL:
        cases=[r for r in rows if r['goal']==[g.x,g.z]]
        active=[r for r in cases if r['reason']=='measured']
        measured=[r for r in active if 'x_mm' in r]
        alerts=[r for r in active if r['insufficient']]
        check(len(cases)==18 and measured,'Incomplete intent')
        stats[str((g.x,g.z))]=dict(n=len(cases),executed=len(active),measured=len(measured),
            flagged=len(alerts),flagged_admitted=sum(r['admitted'] for r in alerts),
            not_flagged_rejected=sum(not r['admitted'] and not r['insufficient'] for r in active),
            reasons=dict(Counter(r['reason'] for r in cases)),
            medians={k:float(np.median([r[k] for r in measured])) for k in
                     ('uncorrected','expected','correction','optimistic','x_mm','absolute_error')})
    files=[HERE/'arrival_authority.py',HERE/'tests/test_arrival_authority.py',observed.RESULT,
           HERE/'carry_adapter.py',HERE/'identified.py',HERE/'instrument_worker.py',fit.VERDICT,
           t.roll.calibrate.RESULT,t.roll.WEIGHTS]
    return dict(sources=hashes(files),gain=gain.tolist(),maximum=maximum,budget=budget,
        rows=rows,summary=stats,post_hoc=True,live=False,external=False,training=False,promotion=False)


if __name__=='__main__':
    result=assess()
    if sys.argv[1:]==['record']:publish(RESULT,result)
    else:check(sys.argv[1:]==['verify'] and result==load(RESULT),'Different analysis')
    print(result['summary'])
