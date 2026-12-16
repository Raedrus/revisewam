from pathlib import Path
from training.revision_v22.contracts import ROOT,DESIGN,check,load,verify,digest,hashes,publish,serial,PANEL

CYCLE='v224-timescales'
BASE=ROOT/'outputs/revision-v224-20261215'
REPORT=ROOT/'reports/revision-v224-20261215'
HERE=Path(__file__).resolve().parent
STORE=BASE/'trials'
PLAN=ROOT/'plans/revision-v224-timescales.json'
AUTH=REPORT/'fit-authority.json'
WEIGHTS=BASE/'frozen'
LOCK=REPORT/'models.json'
MOTION=REPORT/'motion-authority.json'
SCHEDULE=REPORT/'schedule.json'
BLIND=REPORT/'prediction-lock.json'
RESULT=REPORT/'assessment.json'
SEEDS=(22201,22202,22203)


def cfg():
    c=load(PLAN)
    check(c['cycle']==CYCLE and c['source_role']=='A_fit' and c['draws']==list(range(6))
      and tuple(c['seeds'])==SEEDS and c['role']=='intervention_test' and c['lane']=='route'
      and c['parents']==6 and c['attempts']==42 and c['family']=='free' and c['layout']=='tray'
      and c['actions']==[[a.x,a.z] for a in PANEL] and c['pairs']==[[0,2],[2,5],[2,3],[5,6]]
      and not any(c[k] for k in ('training_on_panel','privileged','task_fit','promotion','confirmation')),
      'Invalid enrollment')
    return c


def frozen():
    m=load(LOCK)
    verify(ROOT,load(AUTH)['sources'])
    check(m['fit']==digest(AUTH) and len(m['weights'])==6 and
          all(digest(WEIGHTS/(k+'.pt'))==v['sha'] for k,v in m['weights'].items()),
          'Wrong motion predictor')
    return m
