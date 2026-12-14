import numpy as np
import torch
from types import SimpleNamespace
from training.revision_v2.contracts import ControlV2,load,digest,publish
from training.revision_v21.impulse_collect import PLAN,allocate,Observer,Trace,Captured,SensorTrace
from training.revision_v21.impulse_analysis import compare,aggregate
from training.revision_v21.impulse_model import LEGACY,forecast
from training.world_model.models_v2 import ActionDynamics
from training.revision_v21.motor_worker import FLOATS
import pytest


def packet():
    q=np.array([.1,.25,0,-1.,0,1.,0,.011,.011],np.float32)
    v=np.zeros((128,128,3),np.uint8)
    return ControlV2(np.stack([q]*5),q,v,v,1,0,1,np.array([.34,.115,0],np.float32))


class Broker:
    identity="fake"
    def predict(self,p,px,arm):
        row=np.zeros(FLOATS,np.float32)
        row[64]=1
        row[7]=.011
        return row,"c"*64


def test_motion_ledger_and_dose(monkeypatch,tmp_path):
    cfg=load(PLAN)
    rows=allocate(cfg,set())
    assert len(rows)==108 and len({r["group"] for r in rows})==12
    for j in range(3):
        branch=[r for r in rows if r["stage"]==j]
        assert len({r["point"] for r in branch})==12
        assert all({q["dose"] for q in branch if q["match"]==r["match"]}=={0,1,2} for r in branch)
    p=packet()
    net=ActionDynamics(1)
    blind=ActionDynamics(1)
    blind.command_use.zero_()
    observer=Observer(Broker(),None,[[None,(net,blind)]]*3,dict(stage=1,point=0),tmp_path,cfg)
    raw,_=observer.predict(p,None,"P1")
    info=load(tmp_path/"forecast.json")
    assert np.max(np.ptp(np.array(info["predicted"]["blind"]),axis=0))==0
    assert raw[1]==0 and np.ptp(np.array(info["targets"])[:,1])==pytest.approx(.015,abs=1e-6)
    trace=Trace.__new__(Trace)
    trace.folder,trace.observer,trace.dose,trace.stage=tmp_path,observer,2,1
    trace.q=list(p.q)
    trace.targets=[p.previous]
    def step(self,u):
        assert load(tmp_path/"dose.json")["forecast"]==digest(tmp_path/"forecast.json")
        self.targets.append(u)
    monkeypatch.setattr(SensorTrace,"step",step)
    with pytest.raises(Captured,match="one_step"):
        trace.step(np.array(info["targets"][1],np.float32))
    assert len(trace.targets)==2 and np.array_equal(trace.targets[-1],info["targets"][2])


def test_effective_parents_and_loss():
    cfg=load(LEGACY)["intervention"]
    q=packet().q[-1]
    targets=np.tile(q,(3,1))
    targets[:,1]+=np.array([-.0075,0,.0075])
    predicted={m:targets if m.startswith("action") or m=="target" else np.tile(q,(3,1))
               for m in ("action","action17","action29","action53","blind","blind17","blind29","blind53",
                         "hold","target","velocity")}
    def line(i):
        return dict(status="one_step",pre=q,post=targets[i],action=targets[i],targets=targets,
                    matched=True,predicted=predicted)
    def entry(i):
        return compare(line(1),line(i),i,(i-1)*.0075,cfg,[-.09,.09])
    assert entry(0)["status"]=="ok" and entry(2)["methods"]["action"]["motion"]["joint_mrad"]<1.e-4
    assert compare(line(1),dict(line(0),matched=False),0,-.0075,cfg,[-.09,.09])["status"]=="unmatched"
    assert compare(line(1),line(2),2,.0075,cfg,[-.005,.005])["status"]=="out_of_support"
    rows=[dict(group=str(g),requested=(i-1)*.0075,**entry(i)) for g in range(4) for i in (0,2)]
    m=aggregate(rows,8)
    assert not m["enough"] and m["both_signs"]==m["groups"]==4
    assert m["paired_error_reduction"]["action"]["blind"]["estimate"]==pytest.approx(7.5,abs=.001)
