import numpy as np
import pytest
from training.revision_v21.overlap_training import opportunity
from training.revision_v21.entry_replay import propose
from training.revision_v21.tests.test_route_control import sample,TestWorker as Worker
from training.revision_v2.contracts import PickupV2
from training.revision_v2_progress.model import Reading
from dataclasses import replace


def test_measure_window():
    x=opportunity([(3,None),(6,False),(9,True),(12,True),(14,True)],14)
    assert x["early"]==2 and x["unknown"]==1 and x["max_advance"]==5 and not x["transient"]
    x=opportunity([(3,True),(6,None),(9,True)],9)
    assert x["transient"]
    assert not opportunity([(3,False),(6,True)],6)["early"]
    with pytest.raises(ValueError):
        opportunity([(3,True),(7,True)],7)


def test_shadow_stop():
    class SensorOnly:
        def direct(self,p):
            assert type(p) is Reading and p.q.shape==(5,9) and p.rgb.shape==(4,128,128,3)
            return "stop"
    w=Worker()
    p=sample()
    with pytest.raises(ValueError):
        propose(SensorOnly(),w,p,PickupV2(12,13))
    r=propose(SensorOnly(),w,replace(p,tick=0,exposure=0),PickupV2(12,13))
    assert r==("stop",None,None,None) and not w.calls
