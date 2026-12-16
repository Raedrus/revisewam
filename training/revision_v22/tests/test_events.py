import numpy as np
import pytest
from training.revision_v22.events import SKILLS,Invocation,Scope,reduce_events

def trace():
    q=np.zeros((49,9))
    q[:2,7:]=.01
    q[2:,7:]=.03
    u=q[1:].copy()
    return [Invocation('PLACE',0,3,'finish',True)],q,u


def test_cold_entry_and_no_free_success(monkeypatch):
    monkeypatch.setattr('training.revision_v22.events.tip_pose',lambda q:([0,0,.1],None,None))
    args=trace()
    eligible=reduce_events(Scope(('PLACE',),True),*args,'withdrawn','s')
    assert eligible.Y.value and not eligible.L.eligible and not eligible.C.eligible
    assert eligible.O.tick==2 and eligible.D.tick==1
    assert reduce_events(Scope(SKILLS,True),*args,'withdrawn','s').Y.value is False
    assert reduce_events(Scope((),True),*args,'withdrawn','s').Y.eligible is False
    assert reduce_events(Scope(('PLACE',),False),*args,'withdrawn','s').Y.value is False
    assert reduce_events(Scope(('PLACE',),True),*args,'withdrawn','u').Y.value is None
    assert reduce_events(Scope(('PLACE',),True),*args,'withdrawn','s',True).Y.value is False


def test_recrossing_and_settlement(monkeypatch):
    monkeypatch.setattr('training.revision_v22.events.tip_pose',lambda q:([0,0,.1],None,None))
    turns,q,u=trace()
    scope=Scope(('PLACE',),True)
    q[12,7:]=.01
    outcome=reduce_events(scope,turns,q,u,'withdrawn','s')
    assert outcome.dips==(12,) and outcome.H.value is False and outcome.W.value
    q[-1,7:]=.01
    outcome=reduce_events(scope,turns,q,u,'withdrawn','s')
    assert not outcome.S.eligible and outcome.Y.value is False
    q[-1,7:]=.03
    u[-1,7:]=0.
    assert reduce_events(scope,turns,q,u,'withdrawn','s').Y.value is None


def test_missing_and_no_reentry():
    turns,q,u=trace()
    u[:,7:]=0.
    assert reduce_events(Scope(('PLACE',),True),turns,q,u,'withdrawn','s').O.value is None
    with pytest.raises(ValueError):
        reduce_events(Scope(SKILLS,True),turns+[Invocation('PLACE',3,4,'finish')],q,u,'stop')
    a=reduce_events(Scope(SKILLS,True),[],q[:1],u[:0],'abstain')
    assert a.Y.value is False and not a.S.eligible
