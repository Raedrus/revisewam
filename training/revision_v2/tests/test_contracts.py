import numpy as np
import pytest

from training.revision_v2.contracts import PickupV2,ControlV2,fingers,GOALS,publish
from training.revision_v2.feedback import observed
from training.revision_v2.registry import make


def test_limits():
    for x,z in GOALS:
        normalized=PickupV2(x,z).normalized()
        assert np.allclose(normalized*(22,2)+(10,15),(x,z),atol=1e-6,rtol=0)
    for x,z in [(np.nan,15),(-13,13),(33,13),(0,18),(1,12),(False,True)]:
        with pytest.raises(ValueError):
            PickupV2(x,z)


def test_fingers():
    q=np.arange(45,dtype=np.float32).reshape(5,9)
    f=fingers(q,list(range(2,7)),6)
    assert f.shape==(4,5)
    assert np.all(f[:,3:]==9)
    with pytest.raises(ValueError):
        fingers(q,list(range(1,6)),6)


def test_exposure():
    arr=np.zeros((128,128,3),np.uint8)
    packet=(np.zeros((5,9),np.float32),np.zeros(9,np.float32),arr,arr,3)
    for t in (4,0):
        with pytest.raises(ValueError):
            ControlV2(*packet,t,0,np.zeros(6,np.float32))


def test_masks():
    def e(*args):
        return observed(*args).pack()
    t=e(False,False,False,False,False,False,"u")
    assert t["arrival"] is None and t["task"] is False
    t=e(True,False,False,False,False,False,"u")
    assert t["carry_started"] is False and t["arrival"] is None
    t=e(True,True,False,None,None,False,"u")
    assert t["arrival"] is False and t["opening"] is None
    t=e(True,True,True,False,False,True,"m")
    assert t["seat_given_opening"] is None and t["placement"] is False
    t=e(True,True,True,True,False,True,"s")
    assert t["task"] is None and t["opening"] is None
    assert e(True,True,True,True,True,True,"u")["task"] is None
    assert e(True,True,True,True,True,True,"s")["task"] is True
    assert e(True,True,True,True,True,False,"s")["task"] is False


def test_exclusive(tmp_path):
    p=tmp_path/"history"
    publish(p,b"first")
    with pytest.raises(FileExistsError):
        publish(p,b"again")
    assert p.read_bytes()==b"first"


def test_disjoint():
    previous=set()
    p={"seed":2,"draws":{"demo_fit":4,"actor_qualify":3}}
    m=make(p,previous)
    assert len(m)==49 and len(previous)==7
    with pytest.raises(ValueError):
        make(p,previous)
