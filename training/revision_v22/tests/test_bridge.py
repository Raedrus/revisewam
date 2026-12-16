from dataclasses import replace
import pytest
import torch
from training.revision_v21.tests.test_rollout import world
from training.revision_v21.tests.test_effects import dataset
from training.revision_v21.pools import Lineage
from training.revision_v21.bridge import EventBridge21
from training.revision_v22.bridge import Span,jump_objective,balanced_update
from training.revision_v22.dynamics import jump


def test_between_periodic_refreshes():
    actors,fk,_,s=world(0,1)
    net=EventBridge21(0)
    entry=replace(s,phase=torch.ones_like(s.phase),age=torch.zeros_like(s.age))
    one=jump(actors,fk,net,entry,0,1)
    assert one.phase.item()==2 and one.age.item()==1 and torch.equal(one.visual,s.visual)
    two=jump(actors,fk,net,entry,0,2)
    assert two.phase.item()==0 and two.age.item()==0 and not torch.equal(two.visual,s.visual)


def test_separate_members_and_no_event():
    actors,_,_,s=world(2,1)
    net=EventBridge21(2)
    r=Span(s,0,torch.tensor([[6,0]]),3,torch.zeros(3,40),torch.zeros(3,3,56),
           s.history[0],s.previous[0],s.visual[0],torch.tensor([1,0,-1,-1]),0,1)
    terms=jump_objective(net,actors,r)
    assert {'memory','inputs','guard','timing','direct'}<=terms.keys()
    terms['direct'].backward()
    assert all(p.grad is None for p in net.encoder.parameters())
    assert all(p.grad is None for a in actors for p in a.parameters())
    with pytest.raises(ValueError):
        replace(r,times=torch.tensor([[0,-1]]))
    absent=replace(r,times=torch.tensor([[0,-1]]),duration=0,inputs=torch.empty(3,0,56))
    assert set(jump_objective(net,actors,absent))=={'timing','exit'}


def test_macro_and_local_cannot_train_from_held_out_windows():
    actors,fk,net,w=dataset(n=1,h=3)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001)
    row=Lineage('1','a','A_fit',1,2,'1'*64)
    keys=('joint','visual','exit','recurrent','event','command')
    params=dict(recorded=True,scales={k:1. for k in keys})
    with pytest.raises(ValueError):
        balanced_update(optimizer,net,actors,fk,[w],[replace(row,role='A_access')],**params)
    record=balanced_update(optimizer,net,actors,fk,[w,w],[row,row],**params)
    assert record['parents']==1 and len(record['windows'])==2
