import numpy as np
from training.revision_v22.release_queries import queries
from training.revision_v22 import release_replay
from training.revision_v22.lip_launch import missing


def prefix():
    q=np.tile(np.array([-.48,.06,.76,-2.8,-.10,2.82,1.17,.011,.011],np.float32),(101,1))
    u=q[:-1].copy()
    u[40:,7:]=.04
    q[43:,7:]=.04
    return q,u,[0.,0.,-10.,0.,-5.,0.,0.,0.],'yaw'


def test_future_does_not_change_any_prefix_label():
    assert not missing(release_replay)
    q,u,p,a=prefix()
    before=queries(q,u,p,a)
    for k in (10,40,41,43,65):
        new=u.copy()
        new[k:,7:]=.002
        other=q.copy()
        other[k+1:,7:]=.002
        altered=queries(other,new,p,a)
        for name,arr in before.items():
            assert np.array_equal(arr[:k+1],altered[name][:k+1])
    assert before['chunk'][40,0,7]<.003
    assert (before['chunk'][41:,0,7]>.035).all()
    assert before['opened'][42]==0 and before['opened'][43]==1
    assert not before['mask'][:,1:].any()
    assert (before['events'][:,1:]==-100).all()


def test_lost_grip_masks_motor_label():
    q,u,p,a=prefix()
    q[12:,7:]=.002
    labels=queries(q,u,p,a)
    assert labels['events'][12,0]==2 and not labels['mask'][12:].any()
