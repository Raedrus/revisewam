import numpy as np
import pytest
import torch
from training.revision_v21.executor import guarded, LIMIT, ABORT
from training.revision_v21.motor_worker import FLOATS
from training.revision_v2.actuator import dispatch, imagine
from training.revision_v21.recovery import check_incident


def test_override_and_veto():
    q=np.array([0,0,0,-1.,0,1.,0,.01,.01],np.float32)
    raw=np.zeros(FLOATS,np.float32)
    raw[7]=.002
    raw[64]=1.
    for j in range(3):
        assert guarded(q,raw,j,"P5",0)[4] is False
    raw[-1]=1
    for arm in ("P0","P1","P2","P3","P4"):
        u,_,_,_,override=guarded(q,raw,2,arm,0)
        assert not override and u[7]<.003
    u,_,_,_,override=guarded(q,raw,2,"P5",0)
    assert override and u[7]>.039 and raw[7]<.003
    assert not guarded(q,raw,1,"P5",0)[4]
    raw[1]=.3
    assert guarded(q,raw,2,"P3",4)[2]&LIMIT
    raw[66]=2
    assert guarded(q,raw,2,"P3",4)[2]&ABORT
    assert np.array_equal(dispatch(q,raw[:8]),imagine(torch.tensor(q),torch.tensor(raw[:8])).numpy())
    raw[0]=np.nan
    with pytest.raises(ValueError):
        guarded(q,raw,2,"P3",0)


def test_partial_exclusion():
    d=check_incident()
    assert d["interrupted"]["charged"] and not d["interrupted"]["eligible"]
    assert d["interrupted"]["slot"] not in d["remaining"]
