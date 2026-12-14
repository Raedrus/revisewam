from dataclasses import replace
import numpy as np
import pytest
from training.revision_v21.contracts import Observation21
from training.revision_v21.router import Future,Attempt,Option
from training.revision_v21.route_control import SensorController,options,descriptor,identity
from training.revision_v21.invocation import START,SWITCH,CONTINUE,WIDTH
from training.revision_v21.planner import intents


def sample():
    q=np.array([0.,0.,0.,-1.,0.,1.,0.,.011,.011],np.float32)
    im=np.zeros((960,1280,3),np.uint8)
    return Observation21(im,im.copy(),np.stack([q]*5),q,93,93)


class Sensor:
    def __init__(self):
        self.n=0

    def update(self,images,q,u,flags,refresh):
        assert images.legacy().shape==(4,128,128,3) and q.shape==(5,9) and u.shape==(9,)
        self.n+=1
        return self.n


class TestWorker:
    identity="b"*64
    calls=()

    def predict(self,p,pixel,mode):
        self.calls+=((p.stage,mode),)
        out=np.zeros(WIDTH,np.float32)
        out[7]=.011
        out[64]=1
        return out,"c"*64


class Synthetic:
    swap=False
    veto=False

    def support(self,b,o,a,n):
        if self.veto or o.skill=="GRASP":
            return "unsupported"

    def predict(self,b,o,a,n):
        assert o.skill!="GRASP"
        x=(o.skill=="CARRY")!=self.swap
        return [Future(0.,0.,1.,0.,.9 if x else .1)]

    def value(self,b,n):
        return b


def test_dispatch_changes_only_with_successor_and_resume_preserves_context(tmp_path):
    w=TestWorker()
    m=Synthetic()
    d=SensorController(tmp_path,w,Sensor(),m,8)
    flags=(None,)*5
    obs=sample()
    a,u=d.issue(obs,flags)
    assert a.outcome=="CARRY" and w.calls==((1,START),)
    with pytest.raises(ValueError):
        d.issue(obs,flags)
    d.acknowledge(released=False,failed=False,terminal=False)
    b,u2=d.issue(replace(obs,tick=94,previous=u),flags)
    assert b.options[b.pick].resume and w.calls[-1]==(1,CONTINUE)
    d.acknowledge(released=False,failed=False,terminal=False)
    m.swap=True
    c,u3=d.issue(replace(obs,tick=95,exposure=95,previous=u2),flags)
    assert c.outcome=="PLACE" and w.calls[-1]==(2,SWITCH)
    d.acknowledge(released=True,failed=False,terminal=True)
    z,u4=d.issue(replace(obs,tick=96,exposure=96,previous=u3),flags)
    assert z.outcome=="STOP" and u4 is None and len(w.calls)==3
    assert len(list(tmp_path.glob("*decision.json")))==4


def test_router_refusal_has_no_fallback_and_excess_evidence_denied(tmp_path):
    o=sample()
    panel=options(Attempt(7),intents())
    assert len(panel)==6 and all(descriptor(x,.5).shape==(10,) for x in panel)
    assert len(options(Attempt(7),intents(231)))==18
    with pytest.raises(ValueError):
        identity(o,(None,None,None,None,"IO"))
    w=TestWorker()
    m=Synthetic()
    m.veto=True
    d=SensorController(tmp_path,w,Sensor(),m,10)
    x,u=d.issue(o,(None,)*5)
    assert u is None and x.outcome=="ABSTAIN" and not w.calls
    assert not list(tmp_path.glob("*proposal.json"))
