"""Independent scorer. Never imported by the actor, reviewer, fitter or decision code."""
from collections import Counter
import time
import numpy as np
from training.fixture_seat_evaluation.terminal import score_terminal
from training.revision_v2.evaluate import envelope
from training.revision_v2.sensors import tip_pose,finger_gap_m
from .contracts import ROOT,OUT,check,digest,verify,load,publish

REPORT=ROOT/'reports/revision-v22-release-20261215'
RESULT=REPORT/'place-qualification-external.json'


def score():
    auth=REPORT/'place-qualification-authority.json'
    lock=REPORT/'place-qualification-blind.json'
    decision=REPORT/'place-qualification-sensor.json'
    check(not RESULT.exists() and load(decision)['assigned']==168 and
          load(decision)['lock']==digest(lock) and load(lock)['authority']==digest(auth)
          and load(decision)['authority']==digest(auth) and not load(decision)['promotion'],'Unsealed decisions')
    verify(ROOT,load(auth)['sources'])
    assignments=load(REPORT/'place-qualification-assignments.json')['rows']
    records=load(decision)['records']
    header=load(lock)
    results=[]
    for row in assignments:
        k=row['slot']
        f=OUT/'place-qualification'/k
        record=records[k]
        blind=OUT/'place-qualification-rgb'/(k+'.json')
        vote=load(blind)
        check(record['seal']==digest(f/'seal.json')==vote['seal'] and record['lock']==digest(lock)
              and digest(blind)==header['sources'][k]==record['blind'],'Prediction mismatch')
        grade=dict(slot=k,policy=row['policy'],layout=row['layout'],raw=vote['answer'],
             sensed=record['events']['Y']['value'],scored=False,success=False,reason=record['status'])
        if record['status']=='withdrawn':
            path=OUT/'scoring-only'/'place-qualification'/blind.name
            dump=load(path)
            check(dump['seal']==vote['seal'] and dump['blind']==digest(blind)
                  and vote['locked_ns']<=header['closed_ns'],'Missing review lock')
            q=np.asarray(dump['q'],np.float32)
            with np.load(f/'motion.npz',allow_pickle=False) as m:
                check(np.array_equal(q,m['q'][-1]),'Different terminal state')
            x=score_terminal(dump['state'],envelope(dump['boxes']),tip_z_m=float(tip_pose(q)[0][2]),
                             finger_gap_m=finger_gap_m(q))
            grade.update(scored=True,source=digest(path),success=bool(x['success']),reason=x['status'],
                         checks={key:bool(v) for key,v in x['checks'].items()})
        results.append(grade)
    check(len(results)==len({x['slot'] for x in results})==168,'Lost score')
    stats={}
    for layout in ('IO','OI'):
        for policy in ('original','candidate'):
            xs=[x for x in results if x['layout']==layout and x['policy']==policy]
            check(len(xs)==42,'Wrong denominator')
            stats[layout+'_'+policy]=dict(n=len(xs),scored=sum(x['scored'] for x in xs),
                successes=sum(x['success'] for x in xs),reasons=dict(Counter(x['reason'] for x in xs)),
                false_visual_seats=sum(x['raw']=='s' and not x['success'] for x in xs),
                false_task_wins=sum(x['sensed'] is True and not x['success'] for x in xs),
                physical_only=sum(x['success'] and x['sensed'] is not True for x in xs))
    publish(RESULT,dict(decision=digest(decision),signed_ns=time.time_ns(),rows=results,stats=stats,
                 scope='External scoring and diagnosis only. No model, permission or promotion change.'))
    print(stats)


if __name__=='__main__':score()
