import numpy as np
import pytest
from training.revision_pool_a_audit.geometry import project,clipped,invert,points,crop
from training.revision_pool_a_audit.neighbors import (operators,weights,squared,errors,passes,
                                                      donor_matrix,gain)


def fixture():
    rng=np.random.default_rng(99)
    session=np.repeat(np.arange(10),6)
    cell=np.tile(np.repeat(np.arange(2),3),10)
    ref=session<8
    views={k:squared(rng.normal(size=(60,3))) for k in ("start","rgb","code0","code1","code2")}
    return session,cell,ref,views


def test_no_labels_from_either_held_session():
    session,cell,ref,d=fixture()
    ops,ok=operators(d,np.ones(60,bool),session,cell,ref)
    assert ok.all()
    for op in ops.values():
        m=op-np.eye(len(op))
        assert not m[:,~ref].any()
        assert not m[session[:,None]==session].any()
        assert not m[cell[:,None]!=cell].any()
        assert np.allclose(m.sum(1),-1)


def test_inner_excludes_both_sessions():
    session,cell,ref,_=fixture()
    for i in (3,58):
        ids,nested=donor_matrix(i,cell==cell[i],session,ref)
        for j in ids:
            assert j!=i and session[j]!=session[i]
            assert not {session[i],session[j]}&set(session[nested[j]])
            assert ref[nested[j]].all()


def test_tie_average_is_order_independent():
    dist=np.array([3.,.5,.5,.5,0.])
    got=weights(dist,np.array([1,2,3,4]),3)
    assert np.allclose(got,[0,2/9,2/9,2/9,1/3])
    assert np.allclose(got,weights(dist,np.array([4,3,1,2]),3))


def test_invalid_rows_do_not_participate():
    session,cell,ref,d=fixture()
    ok=np.arange(60)%3!=0
    ops,valid=operators(d,ok,session,cell,ref)
    assert np.array_equal(valid,ok)
    for op in ops.values():
        assert not op[:,~ok].any() and not op[~ok].any()
    _,minimum=operators(d,session<3,session,cell,ref)
    assert np.array_equal(minimum,session<3)
    _,none=operators(d,session<2,session,cell,ref)
    assert not none.any()


def test_vector_rms_and_scalar_mae():
    arr=np.array([[1.,3.],[4.,7.]])
    w=np.array([[1,-1],[-1,1]])
    assert np.allclose(errors({"x":w},np.ones(2,bool),arr)["x"],np.sqrt(12.5))
    assert np.allclose(errors({"x":w},np.ones(2,bool),arr[:,0])["x"],3)


def test_geometry_roundtrip():
    target=np.array([8.,-.21,-8.,.6,-2.,.5])
    p,d=invert(clipped(project(target)))
    assert d["valid"]
    np.testing.assert_allclose(p,target,atol=.005)


def test_clipping_and_bad_masks():
    for offset in (-34.,36.):
        _,record=invert(clipped(project(np.array([offset,0,-9,0,0,0]))))
        assert record["clipped"] and not record["valid"]
    with pytest.raises(ValueError):
        points(np.zeros((128,128,3),np.uint8))
    with pytest.raises(ValueError):
        crop(np.zeros((96,128,3),np.uint8))


def test_screen_requires_both_development_sessions_and_sensitivity():
    scores={key:{1:.11,3:.01} for key in ("train","development","dev0","dev1")}
    assert passes(scores)
    scores["dev1"][1]=-.01
    assert not passes(scores)
    scores["dev1"]={1:.11,3:0}
    assert not passes(scores)
    scores["dev1"]={1:.11,3:.01}
    scores["train"][1]=.099
    assert not passes(scores)
    assert gain(0,0) is None
