import numpy as np
import pytest
from training.revision_v2.contracts import digest, publish, ControlV2
from training.revision_v2.policy import pack, unpack
from training.revision_v21 import events
from training.revision_v21.contracts import Observation21
from training.revision_v21.journal import claim, consumed
from training.revision_v21.roles import make, config, require_fit, schedule, ROLES


def test_no_initial_opening():
    m = events.OpeningMemory()
    assert not m.step(.08,.08,.08) and not m.opened_once
    assert not m.step(.08,.004,.025) and not m.opened_once
    assert m.step(.025,.08,.033) and not m.opened_once
    m.step(.033,.08,.065)
    assert m.opened_once
    m.step(.065,.004,.021)
    assert m.opened_once and not events.OpeningMemory().opened_once


def test_masks(monkeypatch):
    monkeypatch.setattr(events,"lift_ok",lambda q: True)
    monkeypatch.setattr(events,"tip_pose",lambda q: ([0,0,.11],None,None))
    n=50
    q = np.zeros((n+1,9))
    q[:,7:] = .011
    u = q[1:].copy()
    u[2:,7:] = .04
    m=dict(q=q,targets=u,stage=np.r_[0,1,2,2,2,np.repeat(3,45)])
    meta=dict(status="withdrawn",boundaries=dict(lift=1,arrival=2,withdrawal=5,settled=50),arrived=True)
    def ev(v="s"):
        return events.reduce_events(m,meta,v)
    assert ev().D.value and ev().O.value is None and not ev().S.eligible
    q[4:,7:]=.04
    assert ev().Y.value and ev().O.tick==4 and ev().D.tick==2
    assert ev("u").Y.value is None and ev("m").Y.value is False
    q[8,7:]=0
    assert ev().dips==(8,) and ev().Y.value and not ev().H.value
    q[-1,7:]=0
    assert not ev().Y.value and not ev().S.eligible
    q[4:,7:]=.011
    u[2:,7:]=.002
    assert ev().O.value is False and not ev().W.eligible and ev().Y.value is False
    meta.update(status="abstain",arrived=None)
    assert ev().Y.value is False and ev().A.value is None


def test_wire_denial():
    rgb=np.zeros((960,1280,3),np.uint8)
    q=np.zeros((5,9),np.float32)
    with pytest.raises(TypeError):
        Observation21(rgb,rgb,q,q[0],0,0,fixture="IO")
    with pytest.raises(ValueError):
        Observation21(rgb,rgb,q,q[0],0,1)
    p=ControlV2(q,q[0],rgb[:128,:128],rgb[:128,:128],0,0,0,np.zeros(6,np.float32))
    data=pack(p,np.zeros(7,np.float32))
    assert pack(*unpack(data))==data
    with pytest.raises(ValueError):
        unpack(data+b"grade")


def test_budget_and_roles(tmp_path):
    rows=make(config(),set())
    assert len(rows)==176 and len({tuple(r["jitter"]) for r in rows})==12
    assert rows == schedule(ROLES[0])+schedule(ROLES[1])
    with pytest.raises(ValueError):
        schedule("confirm")
    with pytest.raises(ValueError):
        require_fit(rows[-1])
    with pytest.raises(ValueError):
        require_fit(dict(rows[-1],role=ROLES[0]))
    d=tmp_path/"trial"
    claim(d,rows[0],"a")
    with pytest.raises(ValueError):
        consumed(d,rows[0],"a")
    with pytest.raises(FileExistsError):
        claim(d,rows[0],"a")
    publish(d/"seal.json",{"started.json":digest(d/"started.json")})
    assert consumed(d,rows[0],"a")
    with pytest.raises(ValueError):
        consumed(d,rows[0],"b")
