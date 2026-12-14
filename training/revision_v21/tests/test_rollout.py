from dataclasses import replace
import numpy as np
import torch
import pytest
from training.revision_v2.actors import SkillActor
from training.revision_v21.actors import PlaceActor21
from training.revision_v21.executor import guarded
from training.revision_v21.rollout import (PandaFK,ActionDynamics21,guard,step,new_invocation,
                                         proposal,next_flags,factual_prefix)
from training.revision_v21.events import OpeningMemory


def world(j=0,n=3):
    torch.manual_seed(117)
    actors=[SkillActor(j)] if j!=2 else [PlaceActor21("P4") for _ in range(3)]
    for actor in actors:
        actor.eval().requires_grad_(False)
        actor.event.weight.zero_()
        actor.event.bias.zero_()
        actor.event.bias[0]=1
    fk=PandaFK()
    history=torch.tensor([.3,-.2,.2,-2.1,.1,1.9,.6,.012,.012]).repeat(n,5,1)
    visual=torch.randn(n,24)
    goal=torch.rand(n,3 if j else 6)
    s=new_invocation(actors,fk,history,history[:,-1],visual,torch.rand(n,8),goal,
        torch.zeros(n,dtype=torch.long),torch.ones(n,dtype=torch.bool),torch.zeros(n,64))
    return actors,fk,ActionDynamics21(j),s


@pytest.mark.parametrize("j",[0,1,2])
def test_recurrent_gradients(j):
    actors,fk,d,s=world(j)
    x=s
    for i in range(3):
        x,log=step(actors,fk,d,x,recorded=s.previous)
        assert torch.equal(x.visual,s.visual)==(i<2)
        assert torch.all(x.age==(i+1)%3)
        assert torch.equal(x.context,s.context)
    assert x.valid.all() and not torch.equal(x.actor,s.actor)
    arm,events,modes=proposal(actors,fk,x)
    cost=arm.square().mean()+events.square().mean()+x.actor[:,:,:40].mean()
    cost.backward()
    assert all(p.grad is None for a in actors for p in a.parameters())
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in d.parameters())
    assert d.model[-1].weight.grad[9:33].abs().sum()>0
    assert (modes is not None)==(j==2)


def test_guard_matches_and_absorbs():
    rng=np.random.default_rng(940)
    actors,fk,d,s=world(1,n=100)
    cmd=rng.uniform(-.25,.25,(100,8)).astype(np.float32)
    scores=rng.normal(size=(100,3)).astype(np.float32)
    scores[0]=0
    count=torch.arange(100)%5
    u,code,consecutive,veto=guard(s.q,torch.from_numpy(cmd),torch.from_numpy(scores),count)
    for i in range(100):
        raw=np.zeros(353,np.float32)
        raw[:8],raw[64:67]=cmd[i],scores[i]
        v,c,r,l,_=guarded(s.q[i].numpy(),raw,1,"P0",int(count[i]))
        assert np.array_equal(v,u[i].numpy()) and code[i]==c and int(consecutive[i])==l and bool(veto[i])==bool(r&12)
    actors[0].event.bias.zero_()
    after,info=step(actors,fk,d,s)
    assert after.done.all() and info["veto"].all() and not info["issued"].any()
    again,next_log=step(actors,fk,d,after)
    assert torch.equal(again.history,s.history) and not next_log["veto"].any()


def test_events_and_factual_mask():
    x=torch.zeros(1,4,dtype=torch.bool)
    m=OpeningMemory()
    def q(g):
        a=torch.zeros(1,9)
        a[:,7:]=g/2
        return a
    for g,t,h in ((.07,.07,.07),(.02,.08,.03),(.03,.08,.06),(.06,.02,.02),(.02,.08,.07)):
        x=next_flags(x,q(g),q(t),q(h))
        m.step(g,t,h)
        assert x[0].tolist()[:3]==[m.closed_seen,m.request_pending,m.opened_once]
    assert x[0,3]
    x=torch.zeros(1,5,9)
    y=x.clone()
    y[0,2,8]=.000025
    assert factual_prefix(x,y,torch.ones(1,5,dtype=torch.bool)).tolist()==[[True,True,False,False,False]]
    with pytest.raises(ValueError):
        replace(world()[3],visual=torch.rand(3,25))
