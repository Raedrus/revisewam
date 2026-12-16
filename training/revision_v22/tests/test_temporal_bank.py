import numpy as np
import torch
import pytest
from training.revision_v22 import temporal_bank as b
from training.revision_v22.temporal_policy import MotionDecoder
from training.revision_v22.temporal_margin import TemporalMargin
from training.revision_v22.lip_launch import missing


def test_private_temporal_observations_and_stale_decoders():
    assert not missing(b)
    models=[TemporalMargin(8).state_dict() for _ in range(3)]
    decoder=MotionDecoder(models,torch.randn(3,5))
    history=torch.randn(8,4)
    x=torch.randn(6)
    p=torch.randn(6)
    q=torch.randn(1,9)
    original=b.Condition(history,decoder.evidence(history),x,p,torch.zeros(1),torch.zeros(1),decoder)
    actual=p+.002
    future=b.next_condition(original,actual[None],q,q)
    assert torch.equal(history[1:],future.window[:-1])
    assert np.allclose(future.window[-1],b.measured_feature(actual.numpy(),p.numpy(),x.numpy()),rtol=1.e-6)
    assert future.window.data_ptr()!=original.window.data_ptr()
    member=b.BranchP1().eval().requires_grad_(False).with_frame(x[None])
    state=torch.randn(1,64)
    branch=member.for_tick(future,0,state)
    m=branch.decode(state,torch.zeros(1,3),torch.zeros(1,7,6))
    assert m[0].shape==(1,8,8) and m[2] is None
    assert member.condition is None
    with pytest.raises(ValueError):branch.decode(state+1.,torch.zeros(1,3),torch.zeros(1,7,6))


def test_local_step_needs_new_history_and_cannot_mutate_the_live_window():
    from training.revision_v21.tests.test_rollout import world
    from training.revision_v21.rollout import proposal
    from training.revision_v22 import temporal_bank_worker as worker
    assert not missing(worker)
    _,fk,dynamics,state=world(2,1)
    sensor=MotionDecoder([TemporalMargin(8).state_dict() for _ in range(3)],torch.randn(3,5))
    pos=b.pose(fk,state.q)[0]
    window=torch.randn(8,4)
    initial=b.Condition(window,sensor.evidence(window),pos,pos,state.q[:,7:].sum(1),
                        state.previous[:,7:].sum(1),sensor)
    actors=[]
    for i in range(3):
        net=b.BranchP1().requires_grad_(False).eval().with_frame(pos[None])
        net.event.weight.zero_()
        net.event.bias.zero_()
        net.event.bias[0]=1.
        actors.append(net.for_tick(initial,i,state.actor[:,i]))
    before=initial.window.clone()
    branch,future,first=b.advance_local(actors,fk,dynamics,state)
    assert torch.equal(before,actors[0].condition.window) and len(branch)==3 and first['issued'].item()
    assert torch.equal(branch[2].condition.window[:-1],before[1:])
    with pytest.raises(ValueError):proposal(actors,fk,future)
    second=proposal(branch,fk,future)[0]
    second.sum().backward()
    assert any(x.grad is not None for x in dynamics.parameters())
    assert all(p.grad is None for m in actors for p in m.parameters())
