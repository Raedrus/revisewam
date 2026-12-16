from training.revision_v22 import approach_practice as a
from training.revision_v22.lip_launch import missing
import numpy as np
import pytest


def test_approach_support_requires_a_real_second_class():
    assert not missing(a)
    rows=a.assign(a.load(a.PLAN))
    records=[dict(slot=r['slot'],count=50,calls=12,writes=62,
         status='instruction_requested' if r['variation']==0 else 'instruction_horizon') for r in rows]
    assert a.summary(rows,records)['sufficient']
    assert not a.summary(rows,[dict(r,status='instruction_requested') for r in records])['sufficient']
    with pytest.raises(ValueError):a.summary(rows,records[:-1])


def test_instructor_does_not_see_the_approach_increment(monkeypatch):
    class Witness:
        def __init__(self,params):
            self.lost=None
        def step(self,q):return .002
    monkeypatch.setattr(a.s,'Instructor',Witness)
    monkeypatch.setattr(a,'tip_pose',lambda q:(np.array([.4,0.,.055]),np.eye(3),None))
    monkeypatch.setattr(a.teacher,'align',lambda p,k:(np.array([.4,0.,.055]),np.eye(3)))
    monkeypatch.setattr(a.teacher,'step_toward',lambda q,pos,R,jaw:np.r_[pos,jaw])
    monkeypatch.setattr(a,'check_command',lambda q,u:None)
    targets=[]
    assert a.teach(lambda:None,targets.append,np.zeros(8),2.)=='instruction_horizon'
    assert len(targets)==150 and np.isclose(targets[-1][2],.057) and targets[-1][-1]==.002
