import numpy as np
import pytest
from training.revision_v22.clearance_replay import written
from training.revision_v22.lip_launch import missing
from training.revision_v22 import clearance_replay


def test_actuator_mismatch_and_stage_tamper(tmp_path):
    assert not missing(clearance_replay)
    m=dict(q=np.zeros((4,9)),targets=np.zeros((3,9),np.float32),stage=np.arange(3))
    raw=np.zeros(3,dtype=[('stage','i1'),('target','<f4',9)])
    raw['stage']=m['stage']
    raw.tofile(tmp_path/'issued.bin')
    m['targets'].tofile(tmp_path/'readback.bin')
    assert written(tmp_path,m).shape==(3,9)
    m['stage'][0]=2
    with pytest.raises(ValueError):written(tmp_path,m)
    m['stage'][0]=0
    m['targets'][2,0]=.001
    m['targets'].tofile(tmp_path/'readback.bin')
    with pytest.raises(ValueError):written(tmp_path,m)
