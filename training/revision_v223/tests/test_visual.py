from dataclasses import replace
import numpy as np
import pytest
import torch
from training.revision_v221b.tests.test_world import segment
from training.revision_v222.responses import Response
from training.revision_v223 import visual as m,fit,packets,evaluate


def test_mask_denies_action_and_motion():
    a,s=segment()
    w=fit.old.data.windows(a,[(s,1),(s,3)],3)
    u=w.issued[:,0]
    state=w.initial
    for skill in (0,1):
        model=m.Visual(skill,'plain')
        p=model.axes.reshape(8,8,64)
        assert torch.allclose(p@p.transpose(-1,-2),torch.eye(8)[None],atol=1e-6)
    assert torch.equal(m.inputs(state,u,u,True),m.inputs(state,u+.1,u+.1,True))
    assert not torch.equal(m.inputs(state,u,u),m.inputs(state,u+.1,u+.1))
    assert not m.Visual(0,'both')(state,u,u).any()
    with pytest.raises(TypeError):m.Visual(0,'plain')(state,u,u,layout='IO')
    with pytest.raises(ValueError):m.Refresh(Response(0),m.Visual(0,'plain'))


def test_supply_direction_and_temporal_invariance():
    torch.manual_seed(5)
    z=torch.randn(96,64,requires_grad=True)
    h=(torch.randn(96,96)*.01+3).requires_grad_()
    loss=m.supply(h,z)
    loss.backward()
    assert loss>0 and z.grad is None and h.grad.isfinite().all() and h.grad.abs().sum()>0
    assert torch.isfinite(m.supply(torch.zeros_like(h),torch.zeros_like(z)))
    x=z.detach().reshape(24,4,64)
    p=m.Visual(0,'both').axes
    assert torch.allclose(m.sliced(x,p),m.sliced(x+torch.randn(24,1,64),p),atol=1e-6)


@pytest.mark.parametrize('j',[0,1])
def test_training_boundaries(j):
    a,s=segment(j)
    p=Response(j).eval().requires_grad_(False)
    parts=[replace(s,record=replace(s.record,parent=f's{i}',slot=f'q{i}'),draw=i) for i in range(6)]
    before=fit.fingerprint(a),fit.fingerprint(p)
    cfg=dict(fit.settings(),updates=2,sequences=6)
    data,blocks=fit.examples(a,parts,p)
    initial=fit.batches(cfg,77,blocks)
    for name in m.ARMS:
        trained,log=fit.train(a,name,77,data,initial,cfg)
        assert len(log['trace'])==2 and not trained.training
        assert before==(fit.fingerprint(a),fit.fingerprint(p))
    with pytest.raises(ValueError):fit.examples(a,[replace(s,draw=10)],p)
    with pytest.raises(ValueError):packets.Held('s',0,j,s.data,'A_fit')
    with pytest.raises(ValueError):fit.examples(a,[replace(s,record=replace(s.record,role='A_valid'))],p)


def test_pairing_keeps_group_weights():
    groups=np.repeat(range(4),[10,2,1,1])
    a=np.ones((len(groups),5),bool)
    b=a.copy()
    b[:10,1]=False
    seeds=[0,1,2]
    z=evaluate.contrast(dict.fromkeys(seeds,a),dict.fromkeys(seeds,b),groups>=0,groups,seeds)
    assert z['mean']==.25 and not z['positive']
    assert z['rows']['0']['0']['gained']==10
    assert evaluate.rank(np.zeros((42,64)))==0
