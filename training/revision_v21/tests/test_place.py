import numpy as np
import pytest
import torch
from training.revision_v2.sensors import images
from training.revision_v21.views import Views21
from training.revision_v21.fit_place import Evidence,placement_loss,expansion_loss,observed_pairs
from training.world_model.models_v21 import Place21,ResponseExtension21,xy


def data():
    hand=torch.rand(4,3,128,128),torch.rand(4,4,5),torch.rand(4,16,384)
    v=torch.rand(4,3,128,192),torch.rand(4,16,24,384)
    return hand,v,torch.rand(4,64)


def test_rectification_and_slots():
    img=np.random.default_rng(1).integers(0,256,(960,1280,3),dtype=np.uint8)
    v=Views21.observe(img,img)
    assert np.array_equal(v.legacy(),images(img,img))
    with pytest.raises(ValueError):
        Views21(v.pickup,v.wide,v.hand,v.legacy()[3],v.homography)
    h,v,f=data()
    for rectangular in (True,False):
        for mode in ("concat","bilinear","slots"):
            if mode=="slots" and not rectangular:
                continue
            m=Place21(rectangular,mode)
            y=m(h,v if rectangular else (h[0],),f)
            assert y.shape==(4,3) and y.isfinite().all()
    assert xy(16,24).shape==(1,2,16,24)


def test_frozen_response_and_independent_new_gradient():
    torch.manual_seed(31)
    base=Place21().eval().requires_grad_(False)
    samples=data()
    expected=base(*samples).detach()
    model=ResponseExtension21(base).train()
    logits,c=model(*samples)
    assert torch.equal(expected,logits) and torch.equal(c[:,:4],base.reader(*samples[0]))
    assert not base.training and all(not p.requires_grad for p in base.parameters())
    unknown=float("nan")
    labels=torch.tensor([[0,unknown,unknown,0],[1,0,unknown,0],[1,1,1,1],[1,1,0,0]])
    evidence=Evidence.from_fit(labels)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    first=placement_loss(logits,labels,evidence,[(2,3)])
    first["loss"].backward()
    assert model.coeff[-1].weight.grad.abs().sum()>0
    assert model.extra.read[-1].weight.grad.abs().sum()==0
    opt.step()
    opt.zero_grad(set_to_none=True)
    y,z=model(*samples)
    expansion_loss(y,z,labels,evidence)["loss"].backward()
    assert model.extra.read[-1].weight.grad.abs().sum()>0 and torch.equal(expected,base(*samples))
    assert not torch.equal(z[:,4:],z[:,:4])
    assert ResponseExtension21(Place21(),True)(*samples)[1].shape==(4,8)


def test_abort_cannot_train_seating():
    na=float("nan")
    y=torch.tensor([[0,na,na,0],[1,0,na,0],[1,1,1,1],[1,1,0,0],[na]*4])
    x=torch.randn(5,3,requires_grad=True)
    e=Evidence.from_fit(y)
    placement_loss(x,y,e)["loss"].backward()
    assert x.grad[1,2]==0 and x.grad[0,1:].count_nonzero()==0 and x.grad[4].count_nonzero()==0
    weak=Evidence.from_fit(y[:3])
    assert weak.qualified==(True,True,False)
    assert torch.allclose(weak.logits(x)[:,2].sigmoid(),torch.full((5,),.75))
    y[1,2]=0
    with pytest.raises(ValueError):
        Evidence.from_fit(y)


def test_true_joint_order_and_matching_denial():
    y=torch.tensor([[1.,1.,1.,1.],[1.,1.,0.,0.]])
    x=torch.logit(torch.tensor([[.7,.7,.8],[.99,.1,.8]]))
    logits=Evidence((10,10,10),(5,5,5))
    assert logits.probability(x)[0]>logits.probability(x)[1]
    assert x[0].sum()<x[1].sum()
    assert placement_loss(x,y,logits,[(0,1)])["ranking"].item()<.693
    with pytest.raises(ValueError):
        observed_pairs(dict(group=0,slot=1,role="B_new_fit"),dict(group=0,slot=2,role="B_new_valid"),
                       dict(wrist=1.,fingers=1.,tip=1.))
