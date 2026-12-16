import pytest
import numpy as np
from training.revision_v22 import completion_live as t
from training.revision_v22.lip_launch import missing


def fake():
    for g in range(3):
        for rack in ('IO','OI'):
            for pose in t.PANEL:
                pair=str((g,rack,pose))
                for arm in t.ARMS:
                    yield dict(group=g,pair=pair,slot=pair+arm,layout=rack,goal=[pose.x,pose.z],policy=arm,
                        win=True,entry=True,opened=True,clear=True,valid_finish=True,closed_finish=False,
                        before_mm=99.,sustained=True,abort=False,finished=True,calls=2,hold=45,written=47,
                        compared=int(arm=='finish'),request=True,lift=True,reviewed=True,known=True,answer='s',
                        events={'dips':[]},motion=None,status='withdrawn')


def test_frozen_assignment_and_retention():
    assert not missing(t)
    rows=list(fake())
    assert len(t.film_slots(rows))==6
    result=t.summary(rows)
    assert result['allows_qualification'] and result['matched']==42
    rows[2].update(win=False,answer='m')
    changed=t.summary(rows)
    assert not changed['allows_qualification']
    assert changed['changes']['original_to_feedback']['losses']==[rows[2]['pair']]
    rows[3].update(win=False,answer='u')
    assert t.summary(rows)['allows_qualification']
    assert t.summary(rows)['changes']['original_to_feedback']['losses']==[rows[2]['pair']]
    rows[2].update(valid_finish=False,closed_finish=True)
    assert not t.summary(rows)['allows_qualification']
    with pytest.raises(ValueError):t.summary(rows[:-1])
    with pytest.raises(ValueError):t.summary(rows[:-1]+rows[:1])


def test_finish_uses_current_encoders_not_later_clearance(monkeypatch):
    monkeypatch.setattr(t,'tip_pose',lambda q:(q[:3],None,None))
    q=np.zeros((48,9))
    q[:,7:]=.04
    q[1,2]=.089
    q[2:,2]=.106
    log=np.zeros(2,t.executor.LOG)
    log['raw'][:,64]=1.
    log['raw'][1,65]=2.
    log['stage']=2
    m=dict(q=q,targets=np.zeros((47,9)),stage=np.r_[2,2,np.full(45,3)])
    out=t.stopping(m,log,1)
    assert not out['valid_finish'] and out['settled_mm']==106
    q[1,2]=.10
    assert t.stopping(m,log,1)['valid_finish']
    assert t.stopping(m,log,2)['closed_finish']
    log['reason'][1]=t.executor.LIMIT
    assert t.stopping(m,log,1)['issued_finish'] is None
