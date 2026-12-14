"""Small deterministic software checks. All arrays in this file are synthetic."""
import copy
import torch
import numpy as np
import pytest
from training.world_model.models_v2 import ActionDynamics,EventSupport
from training.revision_v2.actors import SkillActor
from training.revision_v2.contracts import load
from training.revision_v2.effects import ARCHIVE
from training.revision_v2.fit import train_base,train_placement,placement_loss,freeze
from training.revision_v2.forecast import Session,train_forecast
from training.revision_v2.targets import upstream,downstream,weights_digest,relabel
from training.revision_v2.planner import CorePlanner,Initial,common_candidates
from training.revision_v2.forecast import empty


def synthetic(n,seed):
    rng=np.random.default_rng(seed)
    def vals(*shape):
        return (.01*rng.normal(size=shape)).astype(np.float32)
    def rgb():
        return rng.integers(0,255,(128,128,3),dtype=np.uint8)
    a,b=[],[]
    for i in range(n):
        hands=dict(arrival_q=vals(9),arrival_tip=vals(3),arrival_hand=rgb(),arrival_finger=vals(4,5),
                   arrival_patch=vals(16,384))
        key=rng.normal(size=12288)
        a.append(dict(**hands,step0_x=vals(1,83),step1_x=vals(1,83),step0_goal=vals(1,6),
              transport=np.array([1,1,1]),view=vals(768),key=key/np.linalg.norm(key),
              lift_q=vals(9),lift_tip=vals(3),lift_hand=rgb(),lift_finger=vals(4,5),lift_patch=vals(16,384)))
        b.append(dict(**hands,step2_x=vals(1,83),nest=rgb(),outcome=np.array([(0,-1),(1,0),(1,1)][i%3]),
                 exit_hand=rgb(),exit_tip=vals(3),exit_q=vals(9),withdrew=np.array(1)))
    return upstream(a,"cpu"),downstream(b,"cpu")


def test_learnable_chain():
    cfg=load(ARCHIVE)
    cfg["train"].update(base_updates=2,outcome_updates=2,forecast_updates=2,context_updates=2,batch_episodes=4)
    torch.manual_seed(17)
    a,b=synthetic(12,1)
    av,bv=synthetic(4,2)
    acts=[SkillActor(i) for i in range(3)]
    for model in acts:
        with torch.no_grad():
            model.event.weight.zero_()
            model.event.bias.zero_()
            model.event.bias[::3]=9.
    hashes=[weights_digest(m) for m in acts]
    steps=[ActionDynamics(i) for i in range(3)]
    base,m=train_base(acts,steps,a,av,cfg["train"],17)
    assert all(m["fixed"])
    (reader,fixture,score),report=train_placement(acts[2],steps[2],b,bv,cfg["train"],17)
    assert not any(report["fixed"])
    with pytest.raises(ValueError):
        relabel(reader,a|{"nest":b["nest"]})
    labels=relabel(reader,a)
    assert labels["arrival"].shape==(12,4)
    def session(i,role):
        return Session(str(i),str(i),role,i,10*i,10*i+5)
    memory=[session(i,"A_fit") for i in range(12)]
    queries=[session(i,"A_valid") for i in range(12,16)]
    net,bank,stats=train_forecast(base,reader,a,memory,av,queries,cfg,17)
    assert stats["forecast"]["nA"]==4 and len(bank[0].entries)==2
    planner=CorePlanner(base,net,score)
    brief=Initial(av["x0"][0],torch.tensor([.468,-.105,1.,0.]),av["view"][0],fixture(bv["nest"])[0])
    choices=common_candidates(3,10)
    result=planner.decide(brief,choices,empty(av["x0"][:3]))
    assert result["goal"] in choices and result["utility"].shape==(3,)
    assert hashes==[weights_digest(m) for m in acts]
    # Independent measurement and feature targets must not alter the reader through auxiliary losses.
    ra,va,qa=copy.deepcopy((reader,fixture,score))
    ra.requires_grad_(True)
    va.requires_grad_(True)
    qa.init.requires_grad_(True)
    losses=placement_loss(ra,va,qa,b)
    (losses["entry"]+losses["exit"]+losses["wrist"]).backward()
    assert not any(p.grad is not None for p in (*ra.parameters(),*va.parameters()))
    assert any(p.grad is not None for p in qa.init.parameters())


def test_single_class_fallback():
    head=EventSupport(3)
    y=torch.tensor([[1,0,-1],[1,1,-1],[1,0,-1]])
    head.fit(y)
    p=head(torch.zeros(1,3)).sigmoid()
    torch.testing.assert_close(p,torch.tensor([[.8,.5,.5]]))
    assert head.fixed.tolist()==[True,False,True]
