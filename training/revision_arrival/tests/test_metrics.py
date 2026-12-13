import numpy as np
import pytest
from training.revision_arrival.metrics import assess, concordance, distance, neighbors


def test_cross_study_ignores_own_reset_and_other_same_source():
    d = distance([0,0,3,5])
    studies = ["a","a","b","b"]
    m = neighbors(d,studies,"other_study")
    assert m.sum()==8 and not m[0,1] and not m.diagonal().any()
    metric,details = assess(d,studies,[0,1,2,4],"other_study")
    assert metric["pairs"]==4 and details[0]["neighbors"]==[2]
    assert details[2]["neighbors"]==[0,1] and details[2]["nearest"]==1.5
    assert details[2]["random"]==1.5
    assert details[0]["median"]==3


def test_constant_and_unsupported():
    d = distance([1,1,1])
    assert assess(d,["a"]*3,[1,2,3],"other_study") is None
    stats,_ = assess(d,["a"]*3,[1,2,3],"leave_reset")
    assert stats["rho"] is None and stats["nearest"]==stats["random"]
    with pytest.raises(ValueError):
        distance([np.nan,1])


def test_concordance():
    assert concordance([2,1,0],[True,True,False])==1
    assert concordance([2,1,0],[False,False,True])==0
    assert concordance([1,1],[False,True])==.5
    assert concordance([1,2],[False,False]) is None
