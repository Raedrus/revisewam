import torch
import numpy as np
from training.world_model.models_v2 import (PandaFK,BaseWorldModelV2,ExpandableGripReader,
                                          FactoredScorer,ForecastBank,STATE,ActionDynamics)
from training.revision_v2.actors import SkillActor
from training.revision_v2.features import robot
from training.revision_v2.dynamics import stage_events,forecast_loss,proper_preference


def test_panda_projection():
    q=torch.randn(12,9)
    tip,pinv=PandaFK()(q)
    for i,x in enumerate(q):
        pose,_,ref=robot(x.numpy())
        np.testing.assert_allclose(tip[i],pose[:3],atol=2e-6)
        np.testing.assert_allclose(pinv[i],ref,atol=2e-6)


def test_skipped_stages_zero_gradient():
    logits=torch.zeros(4,5,requires_grad=True)
    y=torch.tensor([[0,-1,-1,-1,-1],[1,1,0,-1,-1],[1,1,1,0,-1],[1,1,1,1,1]])
    sum(stage_events(logits,y).values()).backward()
    assert torch.equal(logits.grad==0,y==-1)
    assert logits.grad[1,2]>0 and logits.grad[2,3]>0
    assert logits.grad[3,4]<0


def test_missing_hold_does_not_backprop():
    pred={k:torch.ones(3,4,requires_grad=True) for k in ("lift","arrival","delta")}
    y=torch.zeros(3,4)
    y[-1]=torch.nan
    ok=torch.tensor([True,True,False])
    l=forecast_loss(pred,y,y,ok,ok)
    sum(l.values()).backward()
    for x in pred.values():
        assert x.grad[-1].abs().sum()==0 and x.grad.isfinite().all()


def test_action_dependence():
    m=ActionDynamics(1)
    state=torch.zeros(4,STATE)
    g=torch.zeros(4,3)
    u=torch.randn(4,9,requires_grad=True)
    # Check the prediction, not the copied previous-target field.
    m(state,u,g)["state"][:,:64].sum().backward()
    assert u.grad.abs().sum()>0


def test_rollout():
    g,c,p=(SkillActor(j) for j in range(3))
    for actor in (g,c,p):
        torch.nn.init.zeros_(actor.event.weight)
        torch.nn.init.zeros_(actor.event.bias)
        actor.event.bias.data[::3]=5.
    base=BaseWorldModelV2(g,c)
    x=torch.zeros(4,STATE)
    goals=torch.randn(4,6)
    dest=torch.randn(4,3)
    first=base(x,goals,dest)
    alt=base(x,goals,dest,grasp_change=lambda t,a:a+.05)
    assert first["zA"].shape==(4,64)
    assert not torch.allclose(first["xL"],alt["xL"])
    first["survival"].sum().backward()
    assert all(z.grad is None for z in g.parameters())
    assert any(z.grad is not None for z in base.grasp.step.parameters())
    q=FactoredScorer(p).eval()
    a,v=torch.randn(4,4),torch.randn(4,32)
    with torch.no_grad():
        old=q(a,v,dest)["logits"]
        q.widen()
        new=q(torch.cat([a,torch.randn_like(a)],-1),v,dest)["logits"]
        torch.testing.assert_close(old,new,rtol=1e-5,atol=1.e-6)


def test_growth():
    reader=ExpandableGripReader().eval()
    evidence=(torch.randn(2,3,128,128),torch.randn(2,4,5),torch.randn(2,16,384))
    old=reader(*evidence)
    reader.widen().train()
    new=reader(*evidence)
    assert torch.equal(old,new[:,:4]) and new.shape==(2,8)
    assert not any(z.requires_grad for z in reader.core.parameters())
    bank=ForecastBank()
    inputs=tuple(torch.randn(2,n) for n in (64,64,64,768,2,3))
    empty=(torch.zeros(2,7),torch.zeros(2,7))
    before=bank(*inputs,[empty])
    assert torch.equal(before["arrival"],before["prior_lift"]+before["prior_delta"])
    bank.widen()
    assert torch.equal(before["arrival"],bank(*inputs,[empty,empty])["arrival"][:,:4])


def test_joint_preference():
    logits=torch.logit(torch.tensor([[.99,.1],[.7,.7]]))
    pairs=torch.tensor([[1,0]])
    assert proper_preference(logits,pairs)<proper_preference(logits,pairs.flip(1))

