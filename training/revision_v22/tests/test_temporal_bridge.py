"""Synthetic mechanics tests. No motor or planning evidence."""
from dataclasses import replace
from types import MethodType
import numpy as np
import pytest
import torch
from training.revision_v21.pools import Lineage
from training.revision_v21.tests.test_rollout import world
from training.revision_v21.rollout import proposal
from training.revision_v22 import temporal_bridge as g,temporal_bank as b
from training.revision_v22.temporal_bridge_fit import Span,earlier_loss
from training.revision_v22.temporal_margin import TemporalMargin
from training.revision_v22.temporal_policy import MotionDecoder


def fixture():
    _,fk,_,state=world(2,1)
    net=g.TemporalImagination()
    sensor=MotionDecoder([TemporalMargin(8).state_dict() for _ in range(3)],torch.randn(3,5))
    pos=g.pose(fk,state.q)[0]
    window=torch.rand(8,4)
    initial=b.Condition(window,sensor.evidence(window),pos,pos,state.q[:,7:].sum(1),
                        state.previous[:,7:].sum(1),sensor)
    actors=[]
    for i in range(3):
        member=b.BranchP1().eval().requires_grad_(False).with_frame(pos[None])
        member.event.weight.zero_()
        member.event.bias.zero_()
        member.event.bias[0]=1.
        actors.append(member.for_tick(initial,i,state.actor[:,i]))
    future=state.q.repeat(9,1)
    future[:,0]+=torch.arange(1.,10.)*.0007
    original=net.bridge.decode
    def decode(self,features,duration,region):
        y=original(features,duration,region)
        return dict(y,joint_history=future[None,-5:],prior_command=state.q,
                    guard_logits=torch.tensor([[1.,0.,0.]]))
    net.bridge.decode=MethodType(decode,net.bridge)
    with torch.no_grad():
        layer=net.earlier.predict[-1]
        layer.weight.zero_()
        layer.bias.copy_(future[:4].reshape(-1))
    return net,actors,state,fk,future


@pytest.mark.parametrize('duration',[1,3,5,6,8,9,27])
def test_motion_is_rebuilt_from_predicted_joints_only(duration):
    net,actors,s,fk,joints=fixture()
    c=actors[0].condition
    original=c.window.clone()
    branch,end=g.advance_gap(actors,fk,net.bridge,net.earlier,s,0,duration)
    assert end.valid.item() and len(branch)==3
    positions=[g.pose(fk,q[None])[0].numpy() for q in joints[-duration:]]
    prev=c.pose.numpy()
    expected=original.numpy()
    for pos in positions:
        entry=b.measured_feature(pos,prev,c.reference.numpy())
        expected=b.advance(expected,entry)
        prev=pos
    assert np.allclose(expected,branch[0].condition.window.detach().numpy(),atol=2.e-6)
    assert torch.equal(c.window,original)
    assert torch.equal(end.history,torch.cat((s.history,joints[None,-duration:]),1)[:,-5:])
    assert torch.equal(end.actor[:,:,52:54],(end.q[:,None,7:]/.04).expand(-1,3,-1))
    assert (end.age.item(),end.phase.item())==(duration%3,duration%3)
    actual=proposal(branch,fk,end)[0]
    with pytest.raises(ValueError):proposal(actors,fk,end)
    actual.sum().backward()
    assert any(p.grad is not None for p in net.bridge.skip.parameters())
    assert not any(p.grad is not None for m in actors for p in m.parameters())
    if duration>5:
        assert net.earlier.predict[-1].bias.grad is not None


def test_illegal_oldest_prediction_absorbs_and_short_unused_samples_have_no_effect():
    net,actors,s,fk,joints=fixture()
    with torch.no_grad():net.earlier.predict[-1].bias[7]=.041
    child,end=g.advance_gap(actors,fk,net.bridge,net.earlier,s,0,9)
    assert not child and end.done.item() and not end.valid.item()
    child,end=g.advance_gap(actors,fk,net.bridge,net.earlier,s,0,8)
    assert len(child)==3 and not end.done.item()
    with pytest.raises(ValueError):g.advance_gap(actors[::-1],fk,net.bridge,net.earlier,s,0,3)


def test_no_future_or_actor_data_in_endpoint_control_and_two_separate_windows():
    net,actors,s,fk,_=fixture()
    with torch.no_grad():
        net.bridge.when.weight.zero_()
        net.bridge.when.bias.zero_()
        net.bridge.when.bias[12]=10.
        net.bridge.when.bias[g.CAP+1+24]=10.
        net.local.model[-1].weight.zero_()
        net.local.model[-1].bias.zero_()
    assert not net(actors,fk,s,30,endpoint_only=True)['micro']
    rollout=net(actors,fk,s,30,width=2)
    assert rollout['windows']==[(0,10,12),(1,22,24)]
    assert len(rollout['micro'])==4 and rollout['ticks']==24
    assert rollout['final'].valid.item()
    assert not net(actors,fk,s,8)['micro']
    with pytest.raises(TypeError):net(actors,fk,s,30,actual_end=s.q)


def test_earlier_supervision_only_uses_new_fit_readings():
    net,actors,s,_,joints=fixture()
    fit=Lineage('episode','parent','B_old_fit',1,2,'1'*64)
    def loss(n,row,observed):
        span=Span(s,0,torch.tensor([[12,0]]),n,torch.zeros(3,40),torch.zeros(3,n,56),
                    joints[-5:],s.previous[0],s.visual[0],torch.tensor([1,0,-1,-1]),0,1)
        return earlier_loss(net.earlier,net.bridge,span,observed,row)
    assert loss(5,fit,joints[-5:]) is None
    observed=joints[-6:].clone()
    observed[0,0]+=.01
    cost=loss(6,fit,observed)
    cost.backward()
    grad=net.earlier.predict[-1].bias.grad.reshape(4,9)
    assert cost.item()>0 and grad[3,0]!=0 and not grad[:3].any()
    with pytest.raises(ValueError):loss(6,replace(fit,role='B_old_valid'),observed)
    with pytest.raises(ValueError):loss(6,fit,joints[-5:])
    with pytest.raises(ValueError):loss(6,fit,joints[-6:]+.001)
