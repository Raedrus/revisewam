"""Mathematical and permission checks with synthetic inputs. No physical claims."""
import numpy as np
import pytest
import torch
from training.revision_v21.pools import Lineage,Hand,Placement
from training.revision_v22.events import Scope,Invocation,reduce_events
from training.revision_v22.contracts import digest
from training.revision_v22.discovery import (learn,Batch,labels,compare,predictions,redundancy,
                                             group_mean)

CFG=dict(steps=2,lr=.001,regularizer=.01,rank_weight=.1)


def case(call):
    scope=Scope(('PLACE',),True)
    q=np.zeros((49,9))
    q[:2,7:]=.01
    q[2:,7:]=.03
    if call=='missing':
        return reduce_events(scope,[],q[:1],q[:0],'missing')
    if call=='closed':q[:,7:]=.01
    if call=='reclosed':q[-1,7:]=.01
    u=q[1:].copy()
    u[3:]=u[2]
    return reduce_events(scope,[Invocation('PLACE',0,3,'finish',True)],q,u,'withdrawn',
                         call if call in ('s','m','u') else 'u')


def batch(role):
    calls=('s','closed','m','reclosed','u','missing')
    events=tuple(map(case,calls))
    n=len(events)-1
    rows=tuple(Lineage(role+str(i),role+str(i),role,1,2,digest((role+str(i)).encode()))
               for i in range(len(events)))
    hand=Hand(torch.rand(n,3,128,128),torch.rand(n,4,5),torch.rand(n,16,384))
    return Batch(rows,events,tuple(range(n)),Placement(hand,torch.rand(n,3,128,192),
                 torch.rand(n,16,24,384),torch.rand(n,64)))


def test_event_masks_and_equal_parent_weight(monkeypatch):
    monkeypatch.setattr('training.revision_v22.events.tip_pose',lambda q:([0,0,.1],None,None))
    y=labels(batch('B_old_fit').events,'cpu')
    assert (y[0]==1).all() and y[1,0]==0 and y[1,1:3].isnan().all()
    assert y[2,2]==0 and y[3,1]==0 and y[3,2].isnan()
    assert y[4,2:].isnan().all() and y[-1].isnan().all()
    assert group_mean(torch.tensor([5.,1.,1.]),torch.tensor([1,2,2]),torch.ones(3,dtype=torch.bool))==3


def test_transfer_scope_and_measurement(monkeypatch):
    monkeypatch.setattr('training.revision_v22.events.tip_pose',lambda q:([0,0,.1],None,None))
    torch.manual_seed(22)
    old=learn(batch('B_old_fit'),'OLD',None,**CFG)
    new=batch('B_new_fit')
    held=batch('B_new_valid')
    with pytest.raises(ValueError):
        learn(held,'EXTEND',old,**CFG)
    full=learn(new,'EXTEND',old,**CFG)
    width=learn(new,'WIDTH',old,**CFG)
    with pytest.raises(ValueError):
        width.export()
    assert full.extra_gradient>0
    z=full.export()(held.packet.arrival)
    assert torch.equal(z[:,:4],old.head.reader(*held.packet.arrival.triple()))
    with pytest.raises(ValueError):
        predictions(full,new)
    with pytest.raises(ValueError):
        predictions(full,held,range(5))
    q=predictions(full,held)
    shuffled=predictions(full,held,[1,2,3,4,0])
    assert not torch.equal(q[:5],shuffled[:5])
    for rival in (width,learn(new,'SCORE',old,**CFG),learn(new,'FIXTURE',old,**CFG)):
        result=compare(held,predictions(rival,held),q)
        assert result['seating']['known']==2 and result['joint']['denominator']==6
    assert redundancy(z[:,:4],z[:,4:],['a','a','b','b','c'],.1) is not None
    assert redundancy(z[:,:4],torch.zeros_like(z[:,4:]),list(range(5)),.1) is None
