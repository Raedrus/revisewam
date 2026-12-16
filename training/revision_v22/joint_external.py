"""External report only. The uploader, fitter, controller and gate do not import this file."""
from collections import Counter
import time
import numpy as np
from training.fixture_seat_evaluation.terminal import score_terminal
from training.revision_v2.evaluate import envelope
from training.revision_v2.sensors import tip_pose,finger_gap_m
from .contracts import REPORT,OUT,check,digest,load,publish,verify,ROOT

RESULT=REPORT/'supported-motor-external.json'


def audit():
    auth=REPORT/'supported-motor-authority.json'
    sensor=REPORT/'supported-motor-sensor.json'
    lock=REPORT/'supported-motor-lock.json'
    root=OUT/'supported-motor'
    verify(ROOT,load(auth)['sources'])
    check(not RESULT.exists() and load(sensor)['lock']==digest(lock) and
          load(lock)['authority']==digest(auth) and not load(sensor)['promotion'],'No frozen sensor assessment')
    rows=load(REPORT/'supported-motor-assignments.json')['rows']
    results=[]
    for row,trial,record in zip(rows,load(lock)['cases'],load(sensor)['records'],strict=True):
        slot=row['slot']
        f=root/'slots'/slot
        b=root/'blind'/(slot+'.json')
        check(slot==trial['slot']==record['slot'] and trial['seal']==record['seal']==digest(f/'seal.json')
              and trial['blind']==digest(b),'Stale audit source')
        outcome=load(b)
        grade=dict(slot=slot,layout=row['layout'],arm=row['arm'],sensed=record['events']['Y']['value'],
                   raw=outcome['answer'],scored=False,success=False,reason=record['status'])
        if record['status']=='withdrawn':
            source=OUT/'scoring-only'/'supported-motor'/b.name
            info=load(source)
            check(info['blind']==trial['blind'] and info['seal']==trial['seal'] and
                  outcome['locked_ns']<=load(lock)['signed_ns'],'Missing pre-score lock')
            q=np.asarray(info['q'],np.float32)
            with np.load(f/'motion.npz',allow_pickle=False) as m:
                check(np.array_equal(m['q'][-1],q),'Wrong terminal state')
            result=score_terminal(info['state'],envelope(info['boxes']),
                 tip_z_m=float(tip_pose(q)[0][2]),finger_gap_m=finger_gap_m(q))
            grade.update(scored=True,source=digest(source),success=bool(result['success']),
                  reason=result['status'],checks={k:bool(v) for k,v in result['checks'].items()})
        results.append(grade)
    check(len(results)==168,'Inadequate accounting')
    tables={}
    for layout in ('IO','OI'):
        for arm in ('anchor','both'):
            xs=[x for x in results if x['layout']==layout and x['arm']==arm]
            check(len(xs)==42,'Changed denominator')
            tables[layout+'_'+arm]=dict(n=len(xs),scored=sum(x['scored'] for x in xs),
                successes=sum(x['success'] for x in xs),reasons=dict(Counter(x['reason'] for x in xs)),
                false_visual_seats=sum(x['raw']=='s' and not x['success'] for x in xs),
                false_task_wins=sum(x['sensed'] is True and not x['success'] for x in xs),
                physical_only=sum(x['success'] and x['sensed'] is not True for x in xs))
    publish(RESULT,dict(scope='Independent physical scores only. No policy, promotion or learning use.',
                  signed=time.time_ns(),decision=digest(sensor),stats=tables,rows=results))
    print(tables)


if __name__=='__main__':audit()
