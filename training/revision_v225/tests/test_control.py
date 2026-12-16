from types import SimpleNamespace
import numpy as np
import torch
import pytest
from training.revision_v22.contracts import Observation22,PANEL,digest,serial
from training.revision_v22.controller import pack,unpack
from training.revision_v22.decision import Option
from training.revision_v22.planning import Ledger
from training.revision_v225 import inference as brain,live,port


def packet():
    v=np.zeros((960,1280,3),np.uint8)
    return Observation22(v,v,np.zeros((5,9),np.float32),np.zeros(9,np.float32),0,0)


def test_not_a_hidden_input_channel():
    o=packet()
    assert unpack(pack(o),None).key()==o.key()
    for name in (b'score',b'fixture',b'stage',b'pickup',b'success',b'other_trial',b'pose'):
        with pytest.raises(ValueError):unpack(pack(o)+name,None)


def test_decision_and_motor_receipts():
    client=port.Client(None,'b'*64)
    client.pending='a'*64
    with pytest.raises(ValueError):client.decode('c'*64)
    runner=object.__new__(brain.ReleaseWAM)
    runner.closed=False
    runner.pending=['c'*64]
    with pytest.raises(ValueError):runner.decode('a'*64)
    runner.old=packet()
    runner.proposed=(np.ones(9,np.float32),Option('PLACE'),False)
    with pytest.raises(ValueError):runner.accept(packet(),np.zeros(9,np.float32))


def test_goal_substitution_before_decode(monkeypatch):
    from training.revision_v2.control_data import grasp_goal
    monkeypatch.setattr(live,'pickup_frame',lambda *args:(np.array([.46,-.1,.01]),np.array([1.,0.])))
    loc=dict(tab_xyz=[.46,-.1,.01],tab_axis=[1.,0.])
    o=packet()
    goals=[grasp_goal(loc,x).tolist() for x in PANEL]
    d=dict(tick=0,observation=o.key(),selected=2,skill='GRASP',intent=[12,13],
           resume=False,scores=[0.,0.,.9,.7,0.,0.,0.,0.,0.],veto=[None]*9,
           goal=goals[2],details=dict(intent=goals))
    assert live.selected(d,o)==0
    for bad in (dict(goal=goals[3]),dict(intent=[-12,13]),dict(selected=3),dict(skill='CARRY'),
                dict(observation='wrong'),dict(veto=['hold']*9)):
        with pytest.raises(ValueError):live.selected(dict(d,**bad),o)


def test_no_ordered_dispatch_and_no_fallback():
    assert brain.choose([0.]*9,[None]*9) is None
    assert brain.choose([1.]*9,['unsupported']*9) is None
    assert brain.choose([.1]*7+[.2,.9],[None]*9)==8
    assert brain.choose([.1]*7+[.9,.2],[None]*9)==7
    bank=Ledger(30)
    for o in (Option('PLACE'),Option('CARRY'),Option('GRASP',PANEL[2])):
        assert bank.veto(o,True) is None
        assert bank.veto(o,False)
    active=bank.accepted(Option('GRASP',PANEL[0]),False,False)
    assert active.veto(Option('GRASP',PANEL[1]),True)
    assert active.veto(Option('GRASP',PANEL[0],True),True) is None


def test_typed_bank_cannot_borrow_sibling_predictions():
    first=packet()
    q=np.ones((5,9),np.float32)
    later=Observation22(first.workspace,first.wrist,q,first.previous,1,0)
    with pytest.raises(ValueError):later.follows(first,first.previous)
    changed=first.wrist.copy()
    changed[0,0]=1
    stale=Observation22(first.workspace,changed,first.history,first.previous,1,0)
    with pytest.raises(ValueError):stale.follows(first,first.previous)
