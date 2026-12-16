"""Evaluation process only. Physical evidence is never an input to screen, audit or controller."""
from collections import Counter
import time
import sys
import numpy as np
from training.fixture_seat_evaluation.terminal import score_terminal
from training.revision_v2.evaluate import envelope
from training.revision_v2.sensors import tip_pose,finger_gap_m
from training.revision_v22.contracts import check,load,publish,digest,serial
from training.revision_v221 import analysis
from . import screen as t,readout


def describe(records,grades):
    check(len(records)==len(grades)==112 and len({g['slot'] for g in grades})==112,'Missing physical outcome')
    paired=[]
    for r,g in zip(records,grades,strict=True):
        check(r['slot']==g['slot'] and g['scored']==(r['status']=='withdrawn') and
              (g['scored'] or not g['success']),'Reordered or unscored seat')
        paired.append(dict(r,win=g['success'],clear_miss=r['clear'] and not g['success']))
    out=analysis.statistics(paired)
    audit={}
    for l in analysis.LAYOUTS:
        pairs=[(r,g) for r,g in zip(records,grades,strict=True) if r['layout']==l]
        known=[(r,g) for r,g in pairs if r['clear'] and r['rgb']!='u']
        audit[l]=dict(n=len(pairs),scored=sum(g['scored'] for r,g in pairs),
            seats=sum(g['success'] for r,g in pairs),known=len(known),
            correct=sum((r['rgb']=='s')==g['success'] for r,g in known),
            false_rgb_seats=[r['slot'] for r,g in pairs if r['rgb']=='s' and not g['success']],
            false_task_credits=[r['slot'] for r,g in pairs if r['win'] is True and not g['success']],
            uncredited_seats=[r['slot'] for r,g in pairs if r['win'] is not True and g['success']],
            clear_misses=sum(r['clear'] and not g['success'] for r,g in pairs),
            reasons=dict(Counter(g['reason'] for r,g in pairs)))
    out['audit']=audit
    return out


def score():
    check(t.RESULT.exists(),'No frozen sensor decision')
    decision=load(t.RESULT)
    stamp=decision.pop('closed_ns')
    check(stamp>load(t.LOCK)['closed_ns'] and decision['lock']==digest(t.LOCK)
          and serial(readout.analyze())==serial(decision),'Inconsistent sensor lock')
    results=[]
    for r in decision['records']:
        k=r['slot']
        path=t.SINK/(k+'.json')
        g=dict(slot=k,scored=False,success=False,reason=r['status'])
        if r['status']=='withdrawn':
            dump=load(path)
            check(dump['seal']==r['seal'] and dump['blind']==r['blind'],'Detached physical snapshot')
            q=np.asarray(dump['q'],np.float32)
            f=t.STORE/k
            check(load(f/'seal.json')['motion.npz']==digest(f/'motion.npz'),'Changed physical trajectory')
            with np.load(f/'motion.npz',allow_pickle=False) as m:
                check(np.array_equal(q,m['q'][-1]) and r['hold']==45,'Wrong settlement')
            result=score_terminal(dump['state'],envelope(dump['boxes']),
                      tip_z_m=float(tip_pose(q)[0][2]),finger_gap_m=finger_gap_m(q))
            g.update(scored=True,success=bool(result['success']),reason=result['status'],
                     checks={k:bool(v) for k,v in result['checks'].items()},source=digest(path))
        else:check(not path.exists(),'Premature physical grade')
        results.append(g)
    return dict(rows=results,summary=describe(decision['records'],results),sensor=digest(t.RESULT),
                scope='Reporting and falsification only. No updates, ranking or promotion.')


if __name__=='__main__':
    if sys.argv[1:]==['record']:publish(t.SCORE,dict(score(),created=time.time_ns()))
    elif sys.argv[1:]==['verify']:
        saved=load(t.SCORE)
        check(saved.pop('created')>load(t.RESULT)['closed_ns'] and serial(score())==serial(saved),'Scoring changed')
    else:raise ValueError('Wrong operation')
