import numpy as np
import pytest
import torch
from training.revision_v2.calibrate import summarize,summarize_link
from training.revision_v2.integrity import overlaps
from training.revision_v2.interventions import paired,summary
from training.revision_v2.planning_worker import packet,receive
from training.revision_v2.bundle import Start
from training.revision_v2.contracts import load
from training.revision_v2.effects import ARCHIVE


def test_ineligible_carry_is_not_a_negative():
    e=summarize_link(torch.zeros(4,3),torch.tensor([[0,-1,-1],[1,0,-1],[1,1,0],[1,1,-1]]),["L","C","A"])
    assert e["L"]["n"]==4 and e["C"]["n"]==3
    assert e["A"]["n"]==1 and e["A"]["unknown"]==1
    assert e["joint"]["n"]==3
    r=summarize([.5,1],[1,-1])
    assert r["arbitrary_missing_bounds"]==[.125,.625]


def test_photographic_cross_role_reuse():
    d=dict(views={"ws":"x","wr":"y"},role="a",slot="0")
    assert not overlaps([d,d|dict(slot="1")])["ws"]
    assert overlaps([d,d|dict(role="b",slot="2")])["wr"][0]["roles"]==["a","b"]


def test_wire_no_setup_or_labels():
    a=np.zeros((960,1280,3),np.uint8)
    s=Start(a,a,np.zeros((5,9),np.float32),np.zeros(9,np.float32))
    data=packet(s)
    assert packet(receive(data))==data
    with pytest.raises(ValueError):
        receive(data+b"terminal")
    with pytest.raises(TypeError):
        Start(s.workspace,s.wrist,s.measured,s.previous,grade=True)


def test_matched_effects():
    c=load(ARCHIVE)["intervention"]
    def record(delta):
        z=np.zeros(11)
        actual=z.copy()
        actual[1]=delta/3
        return dict(before=z,next=actual,after=z[7:],prediction=actual,reference=z,
                  endpoint=z[7:],matched=True,supported=True,applied=delta)
    samples={v:record(v) for v in c["perturb_rad"]}
    pairs=paired(samples,c,0)
    r=summary([dict(x,stage=0,draw=0) for x in pairs],c)["0"]
    assert not r["supported"] and r["action"]["direction"]==1
    assert r["blind"]["joint_mrad"]>r["action"]["joint_mrad"]
    samples[0.]["matched"]=False
    assert all(r["status"]=="unmatched" for r in paired(samples,c,0))
