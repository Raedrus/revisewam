import numpy as np
import torch
import pytest
from training.revision_v2.control_data import steps
from training.revision_v2.imitate import mini
from training.revision_v22 import release_data as data,release_fit as fit
from training.revision_v22.lip_launch import missing


def example(n):
    q=np.zeros((n+1,9),np.float32)
    u=q[:-1].copy()
    u[:,7:]=.002
    u[n//2:,7:]=.04
    q[n//2+1:,7:]=.04
    chunk,events,mask=steps(q,u)
    def zeros(*size):return np.zeros(size,np.float32)
    xyz=zeros(n+1,6)
    xyz[:,2]=np.linspace(.05,.12,n+1)
    return dict(q=q,prev=q[:-1],xyz=xyz,pinv=zeros(n,7,6),j=zeros(n,6,7),
                desc=zeros(n,768),spatial=np.zeros((n,6,16,16),np.uint8),
                goal=zeros(3),pixel=zeros(7),estimate=zeros(6),index=np.arange(n),
                hist=zeros(n,5,9),age=np.arange(n)%3,chunk=chunk,mask=mask,
                events=events,opened=data.causal_bits(q,u))


def test_normalized_masked_imitation():
    assert not missing(data) and not missing(fit)
    torch.manual_seed(101)
    a,b=example(16),example(28)
    assert a['opened'][8]==0 and a['opened'][9]==1
    inputs=data.prepare([a,b],'cpu')
    assert torch.allclose(inputs['weight'].sum((1,2)),torch.ones(2))
    assert not inputs['weight'][0,16:].any()
    assert not inputs['event_weight'][inputs['events']==-100].any()
    net=fit.ReleaseActor()
    x=mini(inputs,torch.arange(2),False)
    x['estimate'].requires_grad_(True)
    objective=fit.loss(net,x)
    objective.backward()
    assert torch.isfinite(objective) and x['estimate'].grad is None
    assert net.motor.weight.grad.abs().sum()>0
    assert net.event.weight.grad.abs().sum()>0
    assert net.memory.weight_ih_l0.grad.abs().sum()>0
    assert all(p.grad is None for p in net.visual.parameters())
    masked=x['chunk'][~x['mask']].clone()
    x['chunk'][~x['mask']]=masked+1.
    assert torch.equal(objective,fit.loss(net,x))
    assert fit.report([net]*3,inputs)['request_episodes']==2
    del inputs['estimate']
    assert torch.isfinite(fit.loss(net,mini(inputs,torch.arange(2),True,.25)))


def test_pose_and_visual_classes_cannot_replace_jaw_target():
    a=example(18)
    a['chunk'][0,0,7]=.03
    with pytest.raises(ValueError):data.weights(a)


def test_abort_without_a_command_has_event_loss_only():
    a=example(16)
    a['events'][:]=-100
    a['events'][5,0]=2
    a['mask'][5:]=False
    motor,events=data.weights(a)
    assert not motor[5:].any() and events[5,0]==1
