"""Software-only wiring tests. These fixtures never have access to the simulator."""
from types import SimpleNamespace as S
import numpy as np
import pytest
import torch
from training.revision_v2.contracts import DEST
from training.revision_v21.invocation import START,CONTINUE,SWITCH
from training.revision_v22.belief import TaskBelief
from training.revision_v22.contracts import PANEL,Observation22
from training.revision_v22.effects import Effects,Prediction,swap_futures
from training.revision_v22.contracts import digest
from training.revision_v22.encoder import Exposure
from training.revision_v22.live_control import ReviseWAM22,Ack


def build(tmp_path,first='CARRY'):
    events=[]
    class TestTrunk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fixture=lambda *v:None
        def compare(self,b,fixture,summary,ledger,panel,*args,**kwargs):
            skill=first if not events else 'PLACE'
            i=next(i for i,o in enumerate(ledger.offers(panel)) if o.skill==skill)
            return dict(index=i,skill=skill)
    raw=np.r_[np.zeros(7),.012,np.zeros(56),1.,0.,0.,np.zeros(85)].astype(np.float32)
    def motor(p,pixel,mode,extra):
        events.append((p.stage,mode))
        return raw.copy(),'fake'
    forecast=Prediction('fake',digest(raw.tobytes()),(0.,0.),(),0,'demo')
    sensor=S(flags=(True,True,False,False,False),terminal=False,veto=lambda option:None,handoff=1)
    exp=Exposure(torch.zeros(4,384,4,4),torch.zeros(3,128,128),torch.zeros(3,128,192),torch.zeros(16,24,384))
    model=S(qualified=True,identity='a'*64,motor=S(identity='motor',predict=motor,snapshot=lambda:()),
            encoder=S(clear=lambda:None,read=lambda o:exp),actor_key='motor',limit=30,panel=PANEL,
            belief=TaskBelief().eval().requires_grad_(False),trunk=TestTrunk().eval(),limits={},
            instrument=S(measure=lambda *a:sensor),pickup=S(predict=lambda *a:None),
            effects=S(imagine=lambda *a:Effects(torch.zeros(9,64),(None,)*9,(forecast,)*9)),terminal_threshold=0.,
            dictionary=None,evidence=None,refine=False,change_coarse=False)
    return ReviseWAM22(model,tmp_path/'journal'),events,sensor


def obs(t,previous,refresh):
    q=np.array([0.,0.,0.,-1.,0.,.6,0.,.012,.012],np.float32)
    frame=np.zeros((960,1280,3),np.uint8)
    return Observation22(frame,frame,np.stack([q]*5),previous,t,t if refresh else 0)


def test_cold_carry_continue_and_switch(tmp_path):
    wam,calls,sensor=build(tmp_path)
    old=obs(0,np.zeros(9,np.float32),True)
    _,target=wam.step(old,DEST,None)
    for tick in (1,2):
        packet=obs(tick,target,tick==2)
        _,target=wam.step(packet,DEST,Ack(old.key(),target,tick-1))
        old=packet
    assert calls==[(1,START),(1,CONTINUE),(2,SWITCH)]
    sensor.terminal=True
    decision,end=wam.step(obs(3,target,True),DEST,Ack(old.key(),target,2))
    assert decision['skill']=='STOP' and end is None and len(calls)==3


def test_corrupted_write_permanently_closes_invocation(tmp_path):
    wam,calls,_=build(tmp_path,'PLACE')
    old=obs(0,np.zeros(9,np.float32),True)
    _,t=wam.step(old,DEST,None)
    assert calls==[(2,START)]
    with pytest.raises(ValueError):
        wam.step(obs(1,t,False),DEST,Ack(old.key(),t+.1,0))
    with pytest.raises(ValueError):
        wam.step(obs(1,t,False),DEST,Ack(old.key(),t,0))
    assert len(calls)==1


def test_no_motion_on_unexpected_policy_reply(tmp_path):
    wam,calls,sensor=build(tmp_path)
    base=wam.model.motor.predict
    def substitute(*args):
        raw,wire=base(*args)
        raw[1]+=.001
        return raw,wire
    wam.model.motor.predict=substitute
    with pytest.raises(ValueError,match='Motor or observation'):
        wam.step(obs(0,np.zeros(9,np.float32),True),DEST,None)
    assert wam.closed and wam.pending is None and len(calls)==1
    assert 'preview_disagreement' in (tmp_path/'journal').read_text()


def test_terminal_needs_both_sources(tmp_path):
    wam,calls,sensor=build(tmp_path)
    sensor.terminal=True
    wam.model.terminal_threshold=1.
    choice,action=wam.step(obs(0,np.zeros(9,np.float32),True),DEST,None)
    assert choice['skill']=='ABSTAIN' and action is None and not calls


def test_swap_changes_only_consequences():
    a=torch.arange(4*64).reshape(4,64)
    effects=Effects(a,(None,None,None,'veto'),tuple(range(4)))
    b=swap_futures(range(4),effects,0,1)
    assert torch.equal(a[[1,0,2,3]],b.summary) and b.evidence is effects.evidence
    assert effects.veto is b.veto
    with pytest.raises(ValueError):
        swap_futures(range(4),effects,0,3)
