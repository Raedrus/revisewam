import numpy as np
import pytest
from training.revision_v21.clock_probe import estimate,distance,predict,features


def test_absence_and_interval():
    assert estimate([0,0,0],9)==(0.,None)
    assert estimate([0,9,10],9)==(2/3,2)
    assert estimate([1,10,0],9)==(2/3,1)
    assert estimate([3,4,5],9)==(1.,1)
    assert estimate([5,95,96],9)==(1.,88)


def test_causal_prefix():
    ticks=np.arange(0,15,3)
    q=np.arange(15*9).reshape(15,9)
    actions=q[:-1].copy()
    crops=np.zeros((5,4,128,128,3),np.uint8)
    def prefix(t):
        n=sum(ticks<=t)
        return features(q[:t+1],actions[:t],ticks[:n],crops[:n])
    before=prefix(8)
    q[9:]=0
    actions[8:]=0
    crops[3:]=255
    for a,b in zip(before,prefix(8)):
        np.testing.assert_array_equal(a,b)
    assert len(before[0])==54 and len(before[1])==864


def test_joint_visual_and_empty_predictions():
    train=[({"delay":y},[np.array([x]),np.array([w])]) for y,x,w in [(0,9,0),(4,2,3),(5,4,1)]]
    query=[np.array([1]),np.array([0])]
    p=predict(train,query,dict(contrasts=["flat","arm","rgb"],k=1,width=3))
    assert p["arm"]==dict(p=1.,start=2)
    assert p["flat"]==dict(p=2/3,start=3)
    assert np.isfinite(distance([np.zeros(3)]*3,np.ones(3))).all()
