import numpy as np
import pytest
from training.revision_v2.prospective import (Reference,calibrate,PastRows,Nested,CommandErrors,
                                               scaled_error,transport,execution)
from training.revision_v2.monitor import CHANNELS
from training.revision_v2.feedback import Events


def test_calibration_version_and_stream():
    history=tuple(dict(dynamics=.2,forecast=.1,score=.15,execution=None,representation=.5) for _ in range(6))
    ref=Reference("p","action",frozenset({"clean"}),10,history)
    limits=calibrate(ref,2,3,dict.fromkeys(CHANNELS,.01),.06)
    assert limits.bounds["execution"]==1 and limits.bounds["representation"]==.53
    with pytest.raises(ValueError):
        limits.new("p","different",{"q"},20)
    with pytest.raises(ValueError):
        limits.new("p","action",{"clean"},20)
    m=limits.new("p","action",{"q"},20)
    assert m.version=="p"


def test_nested_past_block_only():
    labels=np.arange(16)%2
    p=PastRows("v1",np.zeros((16,2)),labels[:,None],labels,tuple(range(16)),tuple(range(16)))
    with pytest.raises(ValueError):
        Nested(p,1.,10)
    n=Nested(p,1.,22)
    a,b=n.predict(np.zeros(2),np.ones(1),group=20,version="v1",at=30)
    assert b>a
    with pytest.raises(ValueError):
        n.predict(np.zeros(2),np.ones(1),group=9,version="v1",at=30)


def test_emit_before_observe():
    q=CommandErrors("old",np.ones(4),4.)
    q.issue("old",0,"x",np.zeros(4))
    with pytest.raises(ValueError):
        q.successor(2,"x",np.ones(4))
    with pytest.raises(ValueError):
        q.successor(1,"y",np.ones(4))
    q.successor(1,"x",np.ones(4))
    assert q.summary()==.25
    assert transport([.5,.9,.9],Events(False,None,None,None,None))==.25
    assert execution(False,False,True,None)==1.
    assert scaled_error(None,1.,1.,1.) is None
