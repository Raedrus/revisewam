from dataclasses import replace
import numpy as np
import torch
import pytest
from training.revision_v224 import model as m,worker as w
from training.revision_v224.common import PANEL
from training.revision_v2.actors import SkillActor
from training.revision_v2.contracts import ControlV2
from training.world_model.models_v2 import PandaFK


def sample():
    rgb=np.zeros((128,128,3),np.uint8)
    q=np.tile(np.array([.15,.1,.1,-1.65,.1,1.9,.55,.02,.02],np.float32),(5,1))
    goals=np.array([[.46+.001*a.x,-.1,a.z*.001,0.,*a.normalized()] for a in PANEL],np.float32)
    return ControlV2(q,q[-1],rgb,rgb,0,0,0,goals[0]),np.zeros(7,np.float32),goals


def test_proposal_unknown_and_no_private_fields():
    p,px,g=sample()
    raw=w.encode(p,px,g)
    assert all(raw==w.encode(replace(p,goal=x),px,g) for x in g)
    parsed=w.decode(raw)
    assert np.array_equal(parsed[0].goal,g[1])
    with pytest.raises(ValueError):w.decode(raw+b'1')
    tamper=g.copy()
    tamper[-1,2]+=.001
    with pytest.raises(ValueError):w.encode(p,px,tamper)
    with pytest.raises(TypeError):w.encode(p,px,g,arrival_tick=14)
    a=SkillActor(0).eval().requires_grad_(False)
    s=w.entry(a,p,px,g,torch.zeros(1,24))
    assert torch.equal(m.blind(s),m.blind(s)[:1].expand_as(m.blind(s)))
    assert torch.unique(m.context(s),dim=0).size(0)==7


def test_masked_labels_and_reproducibility():
    torch.manual_seed(1)
    x=torch.randn(14,6)
    y=torch.randn(14,5)
    y[0,1]=float('nan')
    mask=torch.ones(14)
    pred=m.apply(m.ridge(x,y,mask,21),x)
    assert torch.isfinite(pred).all()
    y[:,0]=float('nan')
    with pytest.raises(ValueError):m.ridge(x,y,mask,21)


def test_windows_and_absence():
    t=torch.tensor([[0,0],[12,15],[15,40]])
    bins=torch.nn.functional.one_hot(t,51).float()
    labels,spans=m.event_windows(bins,50)
    assert torch.equal(labels,t) and spans[0]==[] and len(spans[1])==1 and len(spans[2])==2
    assert all(sum(b-a for k,a,b in row)<=18 for row in spans)


def test_real_gru_bridge_and_no_history_mutation():
    torch.manual_seed(23)
    p,px,g=sample()
    a=SkillActor(0).eval().requires_grad_(False)
    s=w.entry(a,p,px,g,torch.zeros(1,24))
    x=m.context(s)
    y=torch.zeros(7,455)
    y[:,:336]=torch.randn(7,336)
    target=m.ridge(torch.cat([x,x.new_zeros(7,3)],1),y,torch.ones(7),1)
    start=m.subset(s,slice(0,1))
    before=start.actor.clone()
    u=m.predict_jump(start,a,PandaFK(),x[:1],target,0,0,8)
    v=m.predict_jump(start,a,PandaFK(),x[:1],target,0,0,8,True)
    assert not torch.equal(u.actor,v.actor) and torch.equal(start.actor,before)
