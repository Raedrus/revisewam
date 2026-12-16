import torch
from training.revision_v22 import jaw_risk as r
from training.revision_v22.lip_launch import missing


def test_equal_at_risk_weight_and_independent_maintenance():
    assert not missing(r)
    assert torch.equal(r.at_risk(9,None),torch.full((9,),.25))
    w=r.at_risk(13,8)
    assert w[8]==w[7] and w[8]==w[0] and w[9:].sum()==.25
    old=r.j.weights(8,13)
    assert old[8]==8*old[7]


def test_probabilities_are_pooled_and_gradient_does_not_cross_time():
    x=torch.tensor([[1.,-2.,4.],[10000.,10000.,10000.]],requires_grad=True)
    a=r.share(x)
    assert torch.isfinite(a).all() and torch.allclose(a[0].sigmoid(),x[0].sigmoid().mean())
    assert not torch.allclose(a[0],x[0].mean())
    a[0].mean().backward()
    assert x.grad[1].abs().sum()==0
