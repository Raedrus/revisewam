import torch
from training.revision_v22 import temporal_margin as m
from training.revision_v22.lip_launch import missing


def test_monotone_and_causal():
    assert not missing(m)
    net=m.TemporalMargin(8)
    assert sum(p.numel() for p in net.parameters())==64
    x=torch.rand(2,11,8,4,requires_grad=True)
    y=net(x)
    assert y.shape==(2,11)
    y.sum().backward()
    assert torch.all(x.grad<=0)
    later=x.detach().clone()
    later[:,5:]=100.
    assert torch.equal(net(later)[:,:5],y[:,:5])


def test_censor_and_single_group_cannot_hide_regression():
    assert m.decision(12,10)=='missed' and m.decision(None,None)=='quiet'
    a=dict(exact=61,early=9,missed=19,quiet=4,spurious=0,nll=.4)
    metrics=dict(temporal=a,gru=dict(a,exact=51,nll=1.),current=dict(a,exact=5,nll=2.))
    assert m.screen(metrics,{i:metrics for i in range(8)})['offline_study']
    assert not m.screen(dict(metrics,temporal=dict(a,spurious=2,quiet=2)),
                        {i:metrics for i in range(8)})['offline_study']
    assert not m.screen(metrics,{i:dict(metrics,gru=dict(a,exact=64)) for i in range(8)})['offline_study']
