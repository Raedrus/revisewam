import numpy as np
import torch
import pytest
from training.revision_v2.actors import SkillActor
from training.revision_v21.actors import PlaceActor21, mode_targets
from training.revision_v21.corrections import causal_bits, labels
from training.revision_v21.fit_actor import loss_fields, objective
from training.revision_v2.registry import scheduled
from training.revision_v2.precompute import cached


def test_soft_ramp():
    y=torch.tensor([.002,.005,.0107,.025,.04])
    w=mode_targets(y)
    assert torch.allclose(w@torch.tensor([.002,.0107,.04]),y)


def test_timing():
    q=np.zeros((6,9),np.float32)
    q[:,7:]=.01
    u=q[:-1].copy()
    u[1:,7:]=.04
    q[3:,7:]=.031
    assert causal_bits(q,u).tolist()==[0,0,0,1,1]
    q[4:,7:]=0
    assert causal_bits(q,u).tolist()==[0,0,0,1,1]


def test_teacher_rows():
    e=next(d for r in scheduled() if r["role"]=="demo_fit" and
           (d:=cached(r,2)) and np.max(d["targets"][:,7])>.03)
    q,u=e["q"],e["targets"]
    n=int(np.flatnonzero(u[:,7]>.03)[0])+1
    a=labels(q,u,u[:n])
    assert not a["mask"][:,1:].any() and not (a["events"][:,1:]!=-100).any()
    assert (a["phase"]>=2).any() and (a["opened"][a["phase"]>=2]==1).all()
    b=labels(q[:n+8],u[:n+7],u[:n])
    for k in a:
        assert np.array_equal(a[k][:n+7],b[k])
    fields=loss_fields(e)
    assert np.isclose(fields["weights"].sum(),1.) and np.isclose(fields["eweights"].sum(),1.)


def test_shared_initialization_and_causal_bit():
    torch.manual_seed(224)
    base=SkillActor(2)
    inputs=[torch.randn(3,9,k) for k in (9,9,6,6,9)]
    inputs.extend((torch.zeros(3,9),torch.randn(3,9,24),torch.randn(3,1,8)))
    b,_=base.observe(*inputs)
    goal,inv=torch.randn(3,9,3),torch.randn(3,9,7,6)
    y,evt=base.decode(b,goal,inv)
    for arm in ("P1","P2","P3","P4"):
        a=PlaceActor21(arm).initialize(base)
        obs,_=a.observe(*inputs,torch.zeros(3,9))
        assert torch.allclose(obs,b,atol=1e-6)
        action,logits,modes=a.decode(obs,goal,inv)
        assert torch.allclose(action[...,:7],y[...,:7],atol=1e-6)
        assert torch.allclose(evt,logits,atol=1e-6)
        assert torch.equal(y[...,7]>.0225, action[...,7]>(.021 if arm=="P1" else .0225))
        if arm!="P1":
            assert (modes[...,1]<-1000).all()
        with torch.no_grad():
            a.obs[0].weight[:,-1].fill_(5.)
        changed,_=a.observe(*inputs,torch.ones(3,9))
        assert torch.equal(obs,changed)==(arm!="P4")
