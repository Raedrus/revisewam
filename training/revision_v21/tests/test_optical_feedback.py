import numpy as np
import pytest
from training.revision_v21 import face
from training.revision_v21.face_fit import matrices
from training.revision_v21.face_qualification import alloc,ROLES,N,PRECISION,LIVE


def test_camera_geometry_recovers_known_synthetic_top():
    eye=matrices()
    for height in (19.,21.,23.):
        p=np.array([.75,-.75,height,1.4,-.9,1.,2.,7.])
        uv,z=face.project(p,eye)
        v=face.solve(uv,eye)
        assert v is not None and np.allclose(v[:6],p[:6],atol=.001)
        assert np.allclose(v[6:8],[z.min(),z.max()],atol=.001)
    assert face.solve((None,None),eye) is None


def test_top_gate_can_remove_an_unsafe_seat_but_never_promote_unknown():
    pose=lambda dz:np.array([0.,0.,21.+dz,0.,0.,0.,21.+dz,21.+dz,1.,1.])
    ref=[21.,0.,.20]
    assert face.decide("s",pose(0.),ref)=="s"
    assert face.decide("s",pose(1.45),ref)=="u"
    assert face.decide("s",pose(1.9),ref)=="m"
    assert face.decide("u",pose(0.),ref)=="u"
    assert face.decide("m",pose(0.),ref)=="m"
    assert face.decide("s",None,ref)=="u"
    with pytest.raises(ValueError):
        face.assess(None,{"use_mm":np.array([1.])},None,None)
    with pytest.raises(ValueError):
        face.read(np.zeros(12),None)


def test_new_roles_share_no_siblings():
    rows=alloc(5379,set(),np.zeros((7,9)))
    assert len(rows)==176
    assert all(sum(r["role"]==k for r in rows)==N[k] for k in ROLES)
    assert len({r["group"] for r in rows})==112
    for role in (PRECISION,LIVE):
        for g in {x["group"] for x in rows if x["role"]==role}:
            a,b=[x for x in rows if x["group"]==g]
            assert a["layout"]==b["layout"]
            if role==PRECISION:
                assert a["shim_mm"]+b["shim_mm"]==3.
                assert a["anchor"]==b["anchor"] and a["position"]==b["position"]
            else:
                assert a["mode"]!=b["mode"]
