from itertools import combinations
import numpy as np
import pytest

from training.revision_io_timing.compare import (
    collect,direction,test_statistics as stats,describe,summarize,
)
from training.revision_io_timing.sensors import motion


def test_exhaustive_tie_correction_and_maximum():
    x=np.array([[1,3,4,4],[2,3,3,4],[4,2,2,4],[4,1,1,4]],float)
    y=np.array([0,0,1,1])
    auc,raw,adj,n=stats(x,y)
    brute=[]
    for ids in combinations(range(4),2):
        z=np.zeros(4,int)
        z[list(ids)]=1
        brute.append([abs(direction(a,z)-.5) for a in x.T])
    assert n==6
    exact=np.array(brute)
    np.testing.assert_allclose(auc,[direction(a,y) for a in x.T])
    np.testing.assert_allclose(raw,(exact>=abs(auc-.5)).mean(0))
    np.testing.assert_allclose(adj,(exact.max(1)[:,None]>=abs(auc-.5)).mean(0))
    assert auc[-1]==.5 and raw[-1]==adj[-1]==1
    assert (adj>=raw).all()


def test_balanced_screen_and_reversal():
    x=np.arange(12)[:,None]
    y=np.repeat([0,1],6)
    auc,p,adj,n=stats(x,y)
    assert n==924 and auc[0]==1 and adj[0]==p[0]==2/924
    assert stats(x,1-y)[0][0]==0
    with pytest.raises(ValueError):
        stats(x,np.ones(12,int))


def test_separate_clocks_and_no_future_contamination():
    def row(end):
        return dict(start={},reset_view={},lift={},arrival={},decision=end,
                    series=[dict(height=t) for t in range(end+33)])
    data=[row(4),row(7)]
    keys,x=collect(data)
    assert ("descent",5,"height") not in keys
    assert x[:,keys.index(("descent",4,"height"))].tolist()==[4,4]
    assert x[:,keys.index(("decision",0,"height"))].tolist()==[4,7]
    assert x[:,keys.index(("opening",1,"height"))].tolist()==[5,8]
    assert x[:,keys.index(("withdrawal",23,"height"))].tolist()==[27,30]
    data[0]["series"][5]["height"]=999
    _,new=collect(data)
    idx=[i for i,(k,*_) in enumerate(keys) if k in ("arrival","descent","decision")]
    np.testing.assert_array_equal(x[:,idx],new[:,idx])


def test_sustained_uses_consecutive_ticks_and_direction():
    y=np.repeat([0,1],6)
    x=np.tile(np.arange(12)[:,None],(1,3))
    keys=[("descent",k,"xy") for k in range(3)]
    out,n=describe(keys,x,y)
    assert summarize(out,x,y,n)["sustained"]["tick"]==0
    x[:,1]*=-1
    out,n=describe(keys,x,y)
    assert summarize(out,x,y,n)["sustained"] is None


def test_tip_error_consistent_in_rotated_frame():
    q=np.array([0.,-.5,0.,-1.9,0.,1.3,.7,.012,.011])
    for axis in (np.array([1.,0.]),np.array([.6,.8])):
        m=motion(q,np.array([.34,.115]),axis)
        assert np.isclose(m["xy"],np.hypot(m["along"],m["across"]))
        assert np.isclose(m["gap"],23.) and np.isclose(m["asymmetry"],1.)
