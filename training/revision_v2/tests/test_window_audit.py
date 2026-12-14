import torch
import pytest
from training.revision_v2.calibrate import prior_support
from training.revision_v2.forecast import Session
from training.revision_v2.window_audit import simulate
from training.revision_v2.feedback_roll import update
from training.revision_v2.actors import SkillActor
from training.world_model.models_v2 import PandaFK,ActionDynamics


def test_retrieval_cutoff_includes_neither_siblings_nor_future():
    def row(token,g,t,role="A_fit"):
        return Session(token,g,role,1,t,t+5)
    a=[row("a","1",0),row("b","2",1),row("c","3",2),row("d","4",3)]
    q=[row("e","2",7,"A_valid"),row("f","3",9,"A_valid")]
    assert prior_support(a,["d","c","b","a"],q)==[[3],[0,2,3]]
    with pytest.raises(ValueError):
        prior_support(a,["c","e"],q)


@pytest.mark.parametrize("skill",[0,1,2])
def test_window_starts_and_stops_with_same_frame(skill):
    torch.manual_seed(11)
    actor=SkillActor(skill).requires_grad_(False)
    fk=PandaFK()
    d=ActionDynamics(skill).requires_grad_(False)
    a=torch.randn(2,83)
    a[:,-1]=0
    vision=torch.randn(2,24)
    goal=torch.randn(2,6 if not skill else 3)
    left=simulate(actor,fk,d,"original",a,vision,goal)
    right=simulate(actor,fk,d,"recurrent",a,vision,goal)
    assert all(torch.equal(x[:,0],y[:,0]) for x,y in zip(left,right))
    assert right[0].shape==(2,3,9)
    assert not torch.equal(left[0][:,1],right[0][:,1])
    with pytest.raises(ValueError):
        simulate(actor,fk,d,"blind_recurrent",a,vision,goal)
    a[:,-1]=2
    with pytest.raises(ValueError):
        update(actor,fk,a,right[0][:,0],right[-1][:,0],vision)


def test_window_aborts_are_absorbing():
    actor=SkillActor(1).requires_grad_(False)
    actor.event.weight.zero_()
    actor.event.bias.zero_()
    actor.event.bias[2]=100.
    a=torch.zeros(2,83)
    x=simulate(actor,PandaFK(),None,"static_recurrent",a,torch.zeros(2,24),torch.zeros(2,3))
    assert not x[1].any()
