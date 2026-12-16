import numpy as np
import torch
import pytest
from training.revision_v21.tests.test_rollout import world
from training.revision_v22 import completion_bank as bank,completion_bank_worker as worker
from training.revision_v22 import completion_bank_check as trial
from training.revision_v22.lip_launch import missing


def synthetic(n=1):
    _,fk,dynamics,s=world(2,n)
    finish=bank.FinishReadout()
    finish.centre.zero_()
    finish.scale.fill_(1.)
    finish.weight.zero_()
    finish.bias.fill_(-1.)
    members=[]
    for i in range(3):
        m=bank.LocalFinishP1().eval().requires_grad_(False).with_frame(torch.zeros(1,6))
        m.finish=finish
        m.event.weight.zero_()
        m.event.bias.zero_()
        m.event.bias[1]=1.
        members.append(m)
    return members,fk,dynamics,s


def test_corrected_events_used_for_rollout_and_preserved_abort():
    for mod in (bank,worker,trial):assert not missing(mod)
    actors,fk,dyn,s=synthetic()
    with pytest.raises(ValueError):bank.rollout.proposal(actors,fk,s)
    before=s.actor.clone()
    new,trace=bank.advance(actors,fk,dyn,s)
    assert torch.equal(before,s.actor) and all(m.bound_state is None for m in actors)
    assert trace['issued'].item() and trace['events'].argmax(1).item()==0
    for item in actors:item.finish.bias.fill_(1.)
    end,trace=bank.advance(actors,fk,dyn,s)
    assert end.done.item() and trace['events'].argmax(1).item()==1 and trace['issued'].item()
    for item in actors:item.event.bias[2]=2.
    dead,trace=bank.advance(actors,fk,dyn,s)
    assert not trace['issued'].item() and trace['veto'].item() and dead.done.item()
    assert torch.equal(dead.q,s.q)


def test_stale_margin_and_state_reuse_rejected():
    actors,fk,dyn,s=synthetic(2)
    branch=bank.tick_actors(actors,fk,s)
    changed=s.actor[:,0]+.01
    with pytest.raises(ValueError):branch[0].decode(changed,s.goal,fk(s.q)[1])
    with pytest.raises(ValueError):bank.proposal(branch,fk,s)
    new,_=bank.advance(actors,fk,dyn,s)
    command,_,_=bank.proposal(actors,fk,new)
    command.sum().backward()
    assert any(p.grad is not None for p in dyn.parameters())
    assert not any(p.grad is not None for a in actors for p in a.parameters())
    with pytest.raises(ValueError):worker.parse(b'future')


def test_alternate_veto_or_finger_change_is_not_a_match():
    u=np.zeros(9)
    alt=np.r_[u,0.,0.]
    assert not any(trial.agreement(alt,u,0,True)[1].values())
    alt[-1]=1.
    assert trial.agreement(alt,u,0,True)[1]['veto']
    alt[8]=3.e-5
    assert trial.agreement(alt,u,0,False)[1]['finger']


def test_isolated_imports_omit_training_namespace():
    assert trial.original.OMIT not in trial.modules()
    names={p.name for p in trial.modules()}
    assert not names.intersection({'dataset.py','completion_fit.py','finish_learning.py','completion_live.py'})
    assert {'completion_bank.py','completion_bank_worker.py','finish_head.py'}<=names
