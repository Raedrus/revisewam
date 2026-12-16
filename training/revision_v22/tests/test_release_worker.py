import numpy as np
from dataclasses import replace
import pytest
from training.revision_v2.contracts import ControlV2,DEST
from training.revision_v22 import release_client as c,release_worker as w
from training.revision_v22.lip_launch import missing


def test_admission_sent_once():
    image=np.zeros((128,128,3),np.uint8)
    p=ControlV2(np.zeros((5,9),np.float32),np.zeros(9,np.float32),image,image,
                4,4,2,np.array(DEST,np.float32))
    x=np.zeros(7,np.float32)
    z=np.arange(6,dtype=np.float64)
    blob=c.packet(p,x,c.START,z)
    a,b,m,f=w.parse(blob)
    assert a.stage==2 and np.array_equal(f,z) and m==c.START and np.array_equal(b,x)
    assert w.parse(c.packet(p,x,c.CONTINUE,None))[3] is None
    with pytest.raises(ValueError):c.packet(p,x,c.CONTINUE,z)
    with pytest.raises(ValueError):w.parse(blob+b'1')
    with pytest.raises(ValueError):w.parse(blob[:-1])
    with pytest.raises(ValueError):w.parse(c.packet(replace(p,goal=p.goal+.001),x,c.START,z))
    with pytest.raises(ValueError):c.packet(p,x,c.START,None)


def test_runtime_has_no_teacher_or_grade():
    assert not missing(c) and not missing(w)
    for path in c.runtime_files():
        assert path.exists()
        assert not any(x in path.stem for x in ('audit','teach','grade','outcome','score','review','fit'))
