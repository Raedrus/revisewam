from types import SimpleNamespace
import numpy as np
import pytest
from training.revision_v22 import coord_practice as c
from training.revision_v22.lip_launch import missing


def test_no_stale_launch(monkeypatch):
    assert not missing(c)
    monkeypatch.setattr(c.s.teacher,'align',lambda a,b:(np.zeros(3),np.eye(3)))
    monkeypatch.setattr(c.s,'tip_pose',lambda q:(np.array([0,0,q[0]]),np.eye(3),None))
    q=np.zeros(9)
    q[7:]=.012
    warm=c.Opportunity(None,0)
    delayed=c.Opportunity(None,36)
    a=[warm.step(q) for _ in range(73)]
    b=[delayed.step(q) for _ in range(73)]
    assert warm.first==delayed.first==36
    assert a[36:]==[.04]*37 and b==[.002]*72+[.04]
    cancelled=c.Opportunity(None,36)
    for _ in range(72):assert cancelled.step(q)==.002
    q[0]=.003
    assert cancelled.step(q)==.002
    q[0]=0
    for _ in range(6):assert cancelled.step(q)==.002
    assert cancelled.step(q)==.04


def test_never_count_held_rise_after_release_or_slip():
    height=np.array([50,50,51,52,53.])
    gap=np.ones(5)*21
    assert c.excursion(height,gap,1,2) is None
    assert c.excursion(height,gap,1,3)==3
    assert c.excursion(height,gap,None,None) is None
    gap[2]=13.
    assert c.excursion(height,gap,1,None) is None
    with pytest.raises(ValueError):c.excursion(height,gap,3,1)


def test_condition_does_not_cross_worker_and_calibration_boundaries():
    with pytest.raises(ValueError):
        c.PairActor(SimpleNamespace(transit=SimpleNamespace(),place=SimpleNamespace()),
                    dict(role='actor_qualify',condition='prompt'))
    assert c.CLOCK=={'prompt':0,'delayed':36}
