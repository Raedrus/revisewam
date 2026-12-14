import numpy as np
import torch
import pytest
from training.revision_v21.handoff import MultiViewHandoff21,loss,decision,windows
from training.revision_v21.handoff_collect import Trace,PLAN,assignment,ROLES,HandoffRecorded
from training.revision_v21.handoff_fit import metrics
from training.revision_v2.contracts import load
from training.revision_v21.record import SensorTrace


def test_only_two_skills(monkeypatch,tmp_path):
    tr=Trace.__new__(Trace)
    tr.stage=2
    with pytest.raises(ValueError,match="No PLACE"):
        tr.step(np.zeros(9,np.float32))
    tr.stage=1
    tr.info={}
    tr.q=[np.zeros(9,np.float32)]
    tr.comparison=np.zeros((960,1280,3),np.uint8)
    tr.folder=tmp_path
    tr.views=(tr.comparison,tr.comparison)
    monkeypatch.setattr(SensorTrace,"boundary",lambda self,name:None)
    monkeypatch.setattr("training.revision_v21.handoff_collect.arrival",lambda *a:True)
    with pytest.raises(HandoffRecorded):
        tr.boundary("arrival")
    assert tr.info=={"handoff_sensor_only":True}


def test_groups():
    rows=assignment(load(PLAN),set())
    groups=[{r["group"] for r in rows if r["role"]==k} for k in ROLES]
    assert list(map(len,groups))==[12,8,16] and len(set.union(*groups))==36
    assert len(rows)==144
    for role in ROLES:
        for condition in ("free","flat2"):
            for side in ("IO","OI"):
                assert {r["goal"][0] for r in rows if (r["role"],r["mode"],r["layout"])==
                        (role,condition,side)}=={-12,0,12,32}


def test_blackout_wrist_only_and_missing_gradient():
    parts=(torch.rand(4,2,384,4,4),torch.rand(4,3,112,48),
           torch.tensor([[1.,1.,0.]]*4),torch.rand(4,17))
    model=MultiViewHandoff21(wrist_only=True).eval()
    p=model(*parts)
    parts=tuple(x.clone() for x in parts)
    parts[0][:,1]=42.
    parts[2][:,1]=0.
    assert all(torch.equal(model(*parts)[k],v) for k,v in p.items())
    p["centre"].retain_grad()
    labels=torch.rand(4,3)
    labels[1:]=float("nan")
    value=loss(p,labels,labels,torch.tensor([True,False,False,False]),torch.tensor([1.,0.,-1.,1.]))
    value.backward()
    assert torch.isfinite(value) and torch.count_nonzero(p["centre"].grad[1:])==0
    img=np.zeros((960,1280,3),np.uint8)
    q=np.zeros((5,9),np.float32)
    _,_,valid,_=windows(img,img,q)
    assert decision(q[-1],{},valid,{"threshold":.1}) is None
    assert decision(q[-1],{},[1.,1.,1.],{"threshold":.1}) is None
    assert not metrics([],"multi",load(PLAN)["qualification"])["passed"]
