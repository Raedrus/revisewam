"""Evaluation process only. No optimizer, calibration or controller reads this result."""
import time,sys
from training.fixture_seat_evaluation.terminal import score_terminal
from training.revision_v2.evaluate import envelope
from training.revision_v2.sensors import tip_pose,finger_gap_m
from training.revision_v2.replay import unpack
from . import readout as score
from .common import *
import numpy as np




def evaluate():
    score.verify_results()
    rows=load(score.PROOF)['records']
    results=[]
    for r in rows:
        k=r['slot']
        f=SINK/(k+'.json')
        grade=dict(slot=k,scored=False,seated=False,reason=r['status'])
        if r['status']=='withdrawn':
            x=load(f)
            check(x['blind']==r['blind'] and x['seal']==r['seal'] and r['hold']==45,'Unbound physical snapshot')
            q=np.array(x['q'],np.float32)
            check(np.array_equal(q,unpack(STORE/k/'motion.npz')['q'][-1]),'Wrong terminal joints')
            z=score_terminal(x['state'],envelope(x['boxes']),tip_z_m=float(tip_pose(q)[0][2]),
                             finger_gap_m=finger_gap_m(q))
            grade.update(scored=True,seated=bool(z['success']),reason=z['status'],
                         checks={a:bool(b) for a,b in z['checks'].items()},source=digest(f))
        else:check(not f.exists(),'Premature physical result')
        r.update(grade)
        results.append(grade)
    metrics=score.table(rows,['seated','scored','release','sensor'])
    comparisons=score.compare(rows,'seated')
    return dict(sensor=digest(RESULT),arms=metrics,rows=results,comparisons=comparisons,
       release_misses=[r['slot'] for r in rows if r['release'] and not r['seated']],
       false_seats=[r['slot'] for r in rows if r['sensor'] and not r['seated']],
       raw_false_seats=[r['slot'] for r in rows if r['rgb']=='s' and not r['seated']],
       no_training=True,scope='Reporting and ruling out problems only')


if __name__=='__main__':
    if sys.argv[1:]==['record']:publish(SCORE,dict(evaluate(),created=time.time_ns()))
    else:
        saved=load(SCORE)
        check(saved.pop('created')>load(RESULT)['closed'] and serial(evaluate())==serial(saved),'Changed score')
