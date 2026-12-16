import numpy as np
import pytest
from training.revision_v22 import carry_port as p


def test_no_grasp_identity_in_optical_packet():
    w=np.zeros((960,1280,3),np.uint8)
    h=np.zeros((5,9),np.float32)
    wire=p.payload(w,w,h)
    with pytest.raises(ValueError):p.worker.decode(wire+b'IO')
    with pytest.raises(ValueError):p.worker.decode(wire[:-1])
    with pytest.raises(ValueError):p.payload(w,w,np.c_[h,np.ones(5)])
    assert len(wire)==p.worker.WIRE


def test_worker_has_no_authority_over_motion_or_roles():
    assert all(f.stem not in {'actuator','executor','motor','registry','sim','opening','carry_range_fit',
        'audit','judge','evaluation','terminal','scene','carry_choice'} for f in p.runtime_files())
    with pytest.raises(ValueError):p.worker.validate(dict(candidate={},prior={},setup='IO'))
    w=np.zeros((960,1280,3),np.uint8)
    assert p.worker.propose(dict(candidate={},prior={}),w,w,np.zeros((5,9),np.float32))==dict(reason='invalid_lift')
