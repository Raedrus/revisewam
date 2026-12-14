import torch
from dataclasses import replace
import pytest
from training.revision_v2.repair_fit import corrected_actor,Allocation,Correction
from training.revision_v2.actors import SkillActor
from training.revision_v2.targets import weights_digest


def test_one_legal_row_and_disjoint_refresh():
    torch.manual_seed(978)
    policy=SkillActor(2).eval().requires_grad_(False)
    initial=weights_digest(policy)
    allow=Allocation("v","C2",1,frozenset(["fresh"]),frozenset(["new"]),frozenset(["verification"]),3,1)
    cfg=dict(lr=.002,weight_decay=.1,batch_episodes=2)
    r=Correction("fresh","v",2,15,13,torch.zeros(64),torch.zeros(3),torch.randn(7,6),
          torch.tensor([float('nan')]*7+[.04]),torch.tensor([False]*7+[True]),"teacher_query","one")
    old=replace(r,group="history",source="demo_fit",issued_digest="two")
    trial,meta=corrected_actor(policy,[r],[old],allow,cfg,seed=41)
    assert meta["updates"]==3 and weights_digest(policy)==initial
    assert torch.where((trial.motor.weight!=policy.motor.weight).any(1))[0].tolist()==[7]
    with pytest.raises(ValueError):
        corrected_actor(policy,[r],[old],replace(allow,stream="C1"),cfg,seed=41)
    with pytest.raises(ValueError):
        corrected_actor(policy,[replace(r,source="seat_label")],[old],allow,cfg,seed=41)
    with pytest.raises(ValueError):
        corrected_actor(policy,[replace(r,group="verification")],[old],allow,cfg,seed=41)
    with pytest.raises(ValueError):
        corrected_actor(policy,[replace(r,observed=r.tick+1)],[old],allow,cfg,seed=41)
