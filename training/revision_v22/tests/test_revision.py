import itertools
import math
import torch
import pytest
from training.revision_v21.pools import Lineage,PickupPrefix
from training.revision_v22.archive import seal_coarse, refine, separate
from training.revision_v22.forecast import SceneResidual,crossfit,observed_nll,balanced
from training.revision_v22.revision import Factors,tilt,explain,shapley


def dist(*shape):
    return torch.randn(*shape,dtype=torch.float64).softmax(-1)


def test_bounds_and_changed_support():
    torch.manual_seed(221215)
    p,r=dist(10000,5,4),dist(10000,5,4,2)
    s=torch.rand(10000,5)
    q=torch.rand_like(r)
    old=Factors(s,p,r,q,'v1')
    new=Factors(s,tilt(p,torch.randn_like(p)),tilt(r,torch.randn_like(r)),q,'v1')
    d=explain(old,new,torch.ones_like(s,dtype=torch.bool))
    assert d['certified'].any() and (d['incumbent']!=d['winner']).any()
    assert torch.all((d['after']-d['before']).abs()<=d['radius']+1.e-12)
    with pytest.raises(ValueError):
        explain(old,Factors(s,p,r,1-q,'v1'),torch.ones_like(s,dtype=torch.bool))
    with pytest.raises(ValueError):
        explain(old,Factors(s,p,r,q,'v2'),torch.ones_like(s,dtype=torch.bool))


def test_orthogonal_first_order_and_support():
    f=torch.tensor([[-math.log(2),0.,math.log(2)]],dtype=torch.float64)
    p=torch.ones_like(f)/3
    q=torch.tensor([[0.,1.,0.]],dtype=torch.float64)
    assert ((p*f)*(q-1/3)).sum()==0
    assert abs(float((tilt(p,f)*q).sum())-2/7)<1.e-13
    p=torch.tensor([[.3,.7,0.]])
    v=torch.zeros_like(p,requires_grad=True)
    h=tilt(p,v)
    assert torch.equal(h,p)
    h[0,0].backward()
    assert abs(v.grad[0,1])>0 and v.grad[0,2]==0
    assert tilt(p,torch.tensor([[0.,0.,200.]])).equal(p)


def test_margin_and_shapley():
    s=torch.ones(2,dtype=torch.float64)
    p=s[:,None]
    r=torch.tensor([[[.4,.6]],[[.5,.5]]],dtype=s.dtype)
    R=torch.tensor([[[.6,.4]],[[.3,.7]]],dtype=s.dtype)
    q=torch.tensor([.2,.8],dtype=s.dtype).expand_as(r)
    x=Factors(s,p,r,q,'basis')
    y=Factors(s,p,R,q,'basis')
    delta=explain(x,y,s.bool())
    assert (delta['incumbent'],delta['winner'])==(0,1)
    assert abs(delta['gain'][1]-.18)<1.e-12
    terms=shapley(x,y,0,1,compatible=True)
    assert terms['s']==terms['p']==terms['q']==0 and abs(terms['r']-.24)<1.e-12
    with pytest.raises(ValueError):
        shapley(x,y,0,1,compatible=False)


def lineage(n):
    return [Lineage(str(i),str(i//4),'A_fit',i+1,i+2,f'{i:064x}') for i in range(n)]


def test_medoid_conditional_pairing():
    rows=lineage(32)
    old=torch.eye(4).repeat(8,1)
    code=torch.cat((old,torch.arange(32)[:,None].expand(32,4)//4),1)
    basis=seal_coarse(rows,old)
    dictionary=refine(basis,rows,code)
    j,k=dictionary.targets(code)
    assert torch.equal(j,basis.cells) and dictionary.valid.all()
    assert set(map(tuple,dictionary.pair.flatten(0,1).tolist()))<=set(map(tuple,code.tolist()))
    with pytest.raises(ValueError):
        refine(basis,rows,code+1)
    with pytest.raises(ValueError):
        separate(rows[:10],rows[10:],[Lineage('z','z','A_access',5,6,'f'*64)])
    with pytest.raises(ValueError):
        seal_coarse([Lineage('x','z','A_access',0,1,'1'*64)],old[:1])


def test_no_cross_pool_derivatives_and_nonzero_update():
    torch.manual_seed(22)
    rows=lineage(32)
    x=PickupPrefix(*(torch.randn(32,d) for d in (12288,6,3,4,64,64)))
    valid=torch.ones(4,2,dtype=torch.bool)
    targets=(torch.arange(32)%4,torch.randint(0,2,(32,)))
    prior,folds=crossfit(x,rows,targets,valid,steps=3)
    assert not prior.requires_grad and len(folds)==8
    scene=SceneResidual(valid.shape)
    pred=scene(x,prior)
    assert torch.equal(pred,prior)
    loss=balanced(observed_nll(pred,*targets),rows)
    loss.backward()
    assert scene.net[-1].weight.grad.abs().sum()>0
    with pytest.raises(ValueError):
        scene(x,prior.requires_grad_(True))
