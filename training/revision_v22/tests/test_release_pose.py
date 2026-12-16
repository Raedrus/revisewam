import numpy as np
import pytest
from training.revision_v22 import release_pose as p
from training.revision_v22.lip_launch import missing


def test_pose_control_and_scramble():
    assert not missing(p)
    rng=np.random.default_rng(546)
    x=rng.normal(size=(100,6))*3
    y=x*np.array([-1.,-.5,0.,-.1,-.1,.2])
    data=[(i%4,(a,np.zeros(6),b)) for i,(a,b) in enumerate(zip(x,y))]
    stats,_=p.folds(data)
    assert stats['passed'] and stats['errors']['optical']['p90'][0]<.01
    assert stats['errors']['rotated']['median'][0]>1
    with pytest.raises(ValueError):p.folds([r for r in data if r[0]!=3])


def test_orientation_wrap_and_degenerate():
    x=np.zeros((3,6))
    x[:,3]=179.
    y=x.copy()
    y[:,3]=-179.
    assert np.allclose(p.errors(x,y)[:,2],2.)
    assert np.allclose(p.predict(p.fit(x,y),x),y)
    x[0,0]=np.inf
    with pytest.raises(ValueError):p.predict(p.fit(y,y),x)
