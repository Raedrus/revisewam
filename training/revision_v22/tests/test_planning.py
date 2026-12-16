from dataclasses import replace
import torch
import pytest
from training.revision_v21.tests.test_rollout import world
from training.revision_v21.capability import Calibration
from training.revision_v22.belief import TaskBelief,IntentHead
from training.revision_v22.planning import (Ledger, OptionModel, describe,select,terminal_value,route_loss)
from training.revision_v22.decision import Option
from training.revision_v22.contracts import PANEL
from training.revision_v22.dynamics import jump,Imagination


def test_active_handoff_decided_by_future():
    ledger=Ledger(80,(100,50,0),Option('CARRY'))
    opts=ledger.offers(PANEL)
    masks={o:Calibration(12,20,.5,12,0) for o in opts}
    branches=torch.tensor([[1.,0.,0.]]*7+[[.1,0.,.9],[0.,1.,0.]])
    placed=torch.tensor([0.]*8+[.54])
    next_values=torch.tensor([0.]*7+[.8,0.])
    def decision(future,fresh=True):
        v=terminal_value(branches,placed,future)
        return select(opts,ledger,fresh,v,torch.ones(9)*4,torch.zeros(9),masks,[None]*9)
    assert decision(next_values)['skill']=='CARRY'
    assert decision(next_values.flip(0))['skill']=='PLACE'
    assert decision(next_values.flip(0),False)['skill']=='ABSTAIN'
    after=ledger.accepted(opts[-1],False,True)
    assert after.veto(opts[-2],True)=='post_release' and not after.veto(after.offers(PANEL)[-1],True)
    assert after.veto(opts[0],True)
    with pytest.raises(ValueError):
        terminal_value(branches+.1,placed,next_values)


def test_causal_prefix_and_detached_goal():
    torch.manual_seed(52)
    net=TaskBelief().eval()
    x=[torch.rand(2,4,4,384),torch.rand(2,4,3,128,128),torch.rand(2,4,71)]
    old=net(*x)
    for v in x:v[:,2:]=0
    new=net(*x)
    assert torch.equal(old['state'][:,:2],new['state'][:,:2])
    head=IntentHead().eval()
    with pytest.raises(ValueError):
        head.inverse_training(old['state'],torch.rand(2,4,32),old['state'])


def test_action_sensitive_gradient_only_for_executed_pairs():
    net=OptionModel()
    actions=describe(Ledger(70).offers(PANEL),70,100,'cpu')[None].expand(2,-1,-1)
    summary=torch.randn(2,9,64,requires_grad=True)
    out=net(torch.randn(2,64),actions,summary)
    losses=route_loss(out,torch.tensor([0,2]),torch.ones(2),torch.tensor([1,2]),
                     torch.tensor([10.,11.]),torch.zeros(2,64),torch.tensor([1.,0.]),net.continuation)
    sum(losses.values()).backward()
    assert summary.grad[0,0].abs().sum()>0 and summary.grad[1,2].abs().sum()>0
    assert summary.grad[:,3:].abs().sum()==0


@pytest.mark.parametrize('j',[0,1,2])
def test_imagined_jump_has_actual_actor_summary(j):
    actors,fk,_,state=world(j,n=1)
    net=Imagination(j)
    old=state.actor.clone()
    jumped=jump(actors,fk,net.bridge,state,0,3)
    assert jumped.actor.shape==state.actor.shape and torch.equal(old,state.actor)
    assert torch.allclose(jumped.actor[...,56:],state.actor[...,56:])
    with torch.no_grad():
        net.bridge.when.weight.zero_()
        net.bridge.when.bias.zero_()
        net.bridge.when.bias[1]=10.
    out=net(actors,fk,state,9)
    assert out['summary'].shape==(1,64) and 0<len(out['micro'])<=9
    assert not net(actors,fk,state,9,endpoint_only=True)['micro']
    assert torch.equal(old,state.actor)
