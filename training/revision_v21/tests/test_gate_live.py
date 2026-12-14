import numpy as np
import pytest
from training.revision_v21.gate_live import PLAN,load,choose,allocate
from training.revision_v21.gate_worker import unpack,WIRE
from training.revision_v21.gate_adapter import payload
from training.revision_v21.gate_score import summary


def test_anonymous_arrival_packet():
    im=np.zeros((960,1280,3),np.uint8)
    q=np.ones((5,9),np.float32)
    p=payload(im,im,q)
    assert len(p)==WIRE and np.array_equal(unpack(p)[-1],q)
    for invalid in (p[:-1],p+b"s",bytearray(p)):
        with pytest.raises(ValueError):
            unpack(invalid)
    q[3,6]=np.nan
    with pytest.raises(ValueError):
        payload(im,im,q)


def test_entry_no_fallback():
    for a in (True,False,None):
        for b in (True,False,None):
            assert choose("legacy",a,b) is a
            assert choose("checked",a,b) is b
    with pytest.raises(ValueError):
        choose("automatic",True,False)


def test_count_independent_groups_and_rack_losses():
    rows=[]
    for r in allocate(load(PLAN),set()):
        ok=r["gate"]=="checked"
        rows.append(dict(**r,matched=True,status="completed",A=ok,W=ok,physical=ok,
                         measurement=dict(valid=True),decision=dict(legacy=False)))
    assert summary(rows,"physical")["both"]["both"]==16
    for r in rows:
        if r["layout"]=="IO" and r["draw"]>2:
            r["physical"]=r["gate"]=="legacy"
    trial=summary(rows,"physical")
    assert trial["both"]["both"]==3 and trial["IO"]["losses"]==13 and not trial["repeated"]
    with pytest.raises(ValueError):
        summary(rows[:-1],"physical")
