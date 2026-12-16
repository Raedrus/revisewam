import numpy as np
import pytest
from training.revision_v22 import finish_evidence as e
from training.revision_v22.lip_launch import missing


def test_no_target_is_invented_at_a_timeout():
    assert not missing(e)
    assert e.classify(np.linspace(.05,.09,96))=='censored'
    assert e.classify(np.linspace(.05,.110,96))=='observed'
    with pytest.raises(ValueError):e.classify([.05,.105])
    with pytest.raises(ValueError):e.classify([.07,.12,.119])
    _,events,motion=e.steps(np.zeros((19,9)),np.zeros((18,9)))
    assert np.array_equal(e.supported(events,'observed'),motion)
    mask=e.supported(events,'censored')
    assert (motion&~mask).sum()==8
    assert np.array_equal(mask,events==0)
    assert (events==1).sum()==8


def test_ignored_label_contributes_no_gradient():
    x=np.arange(40,dtype=float)[:,None]
    y=(x[:,0]>35).astype(int)
    w=np.ones(len(y))
    w[-1]=0.
    original=e.logistic(x,y,w)
    y[-1]=0
    repeat=e.logistic(x,y,w)
    assert original==repeat and np.all(np.diff(e.score(x,repeat))>0)


def test_conditional_stopping_separates_false_alarms_and_missing():
    margin=np.array([1,-1,-1,-1.])
    z=np.array([.105,.07,.095,.11])
    r=e.measure(margin,1,z)
    assert r['before_open'] and r['outcome']=='missing'
    margin[2]=0.
    assert e.measure(margin,1,z)['outcome']=='valid'
    margin[1]=1.
    assert e.measure(margin,1,z)['outcome']=='low'
