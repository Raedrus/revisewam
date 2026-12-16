import torch
import pytest
from training.revision_v22.contracts import PANEL
from training.revision_v225 import models as m,routing,learn,sensors
from training.revision_v225.packets import CODES

def trial_menu(n=7):
    arms={k:torch.rand(n,12).tolist() for k in ('blind','command','direct','slow','fast','combined','shuffled')}
    pred=dict(arms=arms,state=torch.rand(n,73).tolist(),events=torch.ones(n,2).tolist())
    return dict(key=torch.rand(12288),intent=torch.randn(n,6),input='test',predictions=[pred]*3)


def test_forecast_boundary_and_normalized_effects():
    x=trial_menu()
    prefix=m.prefix(x,0)
    check=m.seal(m.GraspForecast(4))
    out=check(prefix)
    assert torch.allclose(out.sum(1),torch.ones(7))
    with pytest.raises(ValueError):m.prefix(dict(x,fixture='unseen'),0)
    with pytest.raises(ValueError):m.prefix(dict(x,actual=1),0)
    with pytest.raises(ValueError):m.prefix(dict(x,chosen=2),0)
    with pytest.raises(ValueError):m.prefix(dict(x,score=1),0)
    swap=m.prefix(x,0,'shuffled')
    assert torch.equal(swap.localized_intent,prefix.localized_intent)
    assert torch.equal(swap.pickup_key,prefix.pickup_key)
    assert not torch.equal(swap.grip_prior,prefix.grip_prior)
    assert torch.equal(m.revised(out,torch.zeros_like(out)),out)
    assert torch.allclose(m.marginal(torch.ones(7),out,torch.ones(4)*.5),torch.full((7,),.5))


def test_no_untrained_seat_coordinate():
    net=m.Response().eval()
    net.estimated.fill_(True)
    c=torch.randn(3,4)
    v=torch.randn(3,4,32),torch.randn(3,32)
    pred=net.query(c,v)[0].detach()
    assert pred.shape==(3,2)
    net.core.score.output[-1].bias.data[-1]=1.e6
    assert torch.equal(pred,net.query(c,v)[0])
    reader=learn.ReaderOnly(m.seal(net))
    assert all('score' not in x and 'fixture' not in x for x in reader.state_dict())


def test_no_cross_role_training():
    bad=[(dict(role='B_old_valid'),{})]
    with pytest.raises(ValueError):routing.fit_direct(bad,5,{})
    with pytest.raises(ValueError):routing.prepare(bad,0,None,'route_cal')


def test_router_abi_and_prefix_causality():
    net=m.seal(m.Router())
    inputs=[torch.rand(1,6,*shape) for shape in [(4,384),(3,128,128),(71,)]]
    prefix=net.encode(*(x[:,:3] for x in inputs))
    for x in inputs:x[:,3:]=100.
    all_=net.encode(*inputs)
    assert torch.allclose(prefix['state'],all_['state'][:,:3],atol=1.e-5)
    d=torch.tensor([routing.descriptor(0,i,False,0) for i in range(len(PANEL))])
    z=net.imagine(prefix['state'][:,-1],d[None],torch.zeros(1,len(PANEL),64))
    assert z['successor'].shape==(1,7,64)
    assert CODES==[[a.x,a.z] for a in PANEL]
