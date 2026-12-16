import torch
from training.revision_v22 import jaw_projection as p


def sample():
    g=torch.Generator().manual_seed(123)
    valid=torch.tensor([[True,False,True,True],[True,True,True,True]])
    return dict(features=torch.randn(2,4,3,2,generator=g),valid=valid,group=torch.arange(2),
                weight=valid.float(),focus=valid.float())


def test_quadratic_matches_direct_masked_calculation():
    x=sample()
    v=torch.arange(6,dtype=torch.float64)
    d,m,t=p.grams(x,[0],.7)
    s=(6*x['features'][0,[0,2,3]].double()*v.reshape(3,2)).sum(-1)
    assert torch.allclose(v@d@v,s.var(1,unbiased=False).mean())
    assert torch.allclose(v@m@v,s.mean(1).square().mean())
    assert torch.allclose(v@t@v,(s[2]-s[1]).mean().square()/3)


def test_projection_excludes_entire_group_and_invalid_ticks():
    x=sample()
    dg=p.grams(x,[0],.7)
    cfg=dict(focus=.7,ridge=.04,mean=4.,slope=2.)
    prior=torch.arange(6).reshape(3,2).float()
    a,d=p.project(dg,x,prior,[0],cfg)
    x['features'][1]=float('nan')
    x['features'][0,1]=float('nan')
    b,_=p.project(dg,x,prior,[0],cfg)
    assert torch.equal(a,b) and d['reduction']>0 and d['residual']<1.e-9


def test_conservation_gate():
    y=dict(n=10,requests=10,partial=2,split=3,labels=1000,label_errors=4,post_reclose=0,rise=[10.]*3)
    candidate=dict(y,partial=1,split=2)
    assert p.permitted(y,candidate,y)
    assert not p.permitted(y,dict(candidate,rise=[10.,10.,7.]),y)
    assert not p.permitted(y,dict(candidate,requests=9),y)
