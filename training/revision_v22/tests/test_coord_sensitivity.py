import numpy as np
import pytest
from training.revision_v22 import coord_sensitivity as s
from training.revision_v22.lip_launch import missing


def test_swap_only_after_alignment_and_only_selected_finger_channels():
    assert not missing(s)
    a=dict(q=np.ones((5,9)),u=np.ones((5,9))*2)
    b=dict(q=np.ones((5,9))*3,u=np.ones((5,9))*4)
    for mode in s.VARIANTS:
        q,u=s.change(a,b,mode)
        assert np.array_equal(q[:,:7],a['q'][:,:7]) and np.array_equal(u[:,:7],a['u'][:,:7])
        assert np.array_equal(q[0],a['q'][0]) and np.array_equal(u[0],a['u'][0])
        assert (q[1:,7:]==(3 if mode in ('measured','both') else 1)).all()
        assert (u[1:,7:]==(4 if mode in ('command','both') else 2)).all()
    assert (a['q']==1).all() and (a['u']==2).all()
    with pytest.raises(ValueError):s.change(a,b,'action')
