from dataclasses import fields,replace
import pytest
import torch
from training.revision_v2.actors import SkillActor
from training.revision_v221b import world_train as w


def segment(skill=0):
    n=16
    actor=SkillActor(skill).eval().requires_grad_(False)
    q=torch.tensor([.1,.2,.3,-1.7,.1,1.8,.5,.016,.016])
    state=q.repeat(n,5,1)
    clock=torch.arange(n)%3
    data=dict(actor=torch.zeros(n,64),history=state,previous=q.repeat(n,1),
              age=clock,phase=clock,visual=torch.zeros(n,24),goal=torch.zeros(n,6 if skill==0 else 3),
              severe=torch.zeros(n,dtype=torch.long),issued=q.repeat(n,1),post=q.repeat(n,1),
              event=torch.zeros(n,dtype=torch.long),outcome=torch.zeros(n,dtype=torch.long))
    data['event'][-1]=data['outcome'][-1]=1
    record=w.Lineage('a','b','A_fit',1,2,'c'*64)
    return actor,w.Segment(record,0,skill,data)


def test_access_denial_and_no_skill_crossing():
    a,s=segment()
    with pytest.raises(ValueError):replace(s,record=replace(s.record,role='A_valid'))
    with pytest.raises(ValueError):replace(s,data=dict(s.data,terminal_status=torch.ones(len(s))))
    with pytest.raises(ValueError):w.windows(a,[(s,8)],9)
    with pytest.raises(ValueError):w.train(a,[s],dict(train_draws=[0],diagnostic_draws=[0]),False)


def test_prefix_invariance_to_future():
    a,s=segment()
    x=w.windows(a,[(s,0)],3)
    s.data['visual'][2:].fill_(1.)
    s.data['actor'][1:].fill_(1.)
    y=w.windows(a,[(s,0)],3)
    for field in fields(x.initial):
        u,v=getattr(x.initial,field.name),getattr(y.initial,field.name)
        assert torch.equal(u,v) if torch.is_tensor(u) else u==v
    assert not torch.equal(x.hidden,y.hidden)


@pytest.mark.parametrize('skill',[0,1])
def test_actual_gru_training_and_masked_control(skill):
    torch.manual_seed(46)
    a,s=segment(skill)
    cfg=dict(train_draws=[0],diagnostic_draws=[7],per_parent=3,seed=430,lr=.001,updates=6)
    u=w.windows(a,[(s,0)],3)
    for blind in [False,True]:
        dyn,log=w.train(a,[s],cfg,blind)
        assert len(log)==6
        origin=dyn(u.initial,u.issued[:,0])[0]
        perturbed=dyn(u.initial,u.issued[:,0]+.001)[0]
        assert torch.equal(origin,perturbed)==blind
        assert w.measure(a,dyn,s)['windows']==8
