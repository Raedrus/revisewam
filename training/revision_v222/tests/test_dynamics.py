from dataclasses import replace
import numpy as np
import pytest
import torch
from training.revision_v221b.tests.test_world import segment
from training.revision_v222 import sources as d,fit,assess
from training.revision_v222.responses import Response,Control
from training.revision_v21.rollout import ActionDynamics21


@pytest.mark.parametrize('skill',[0,1])
def test_actor_coupling_and_mask(skill):
    torch.manual_seed(4)
    a,s=segment(skill)
    expected={}
    parts=[]
    for i in d.FIT:
        r=replace(s.record,parent=f'p{i}',slot=f'a{i}',source=str(i)*64)
        parts.append(replace(s,record=r,draw=i))
        expected[r.slot]=(r,i)
    cfg=d.cfg()
    cfg['budget'].update(per_parent=1,updates_per_fit=3)
    x,trace=fit.train(a,parts,expected,cfg,cfg['seeds'][0],False)
    y,blind=fit.train(a,parts,expected,cfg,cfg['seeds'][0],True)
    assert trace['initial']==blind['initial'] and trace['samples']==blind['samples']
    w=d.data.windows(a,[(s,1),(s,3)],9)
    state=w.initial
    u=w.issued[:,0]
    for p,q in zip(y(state,u),y(state,u+.001)):assert torch.equal(p,q)
    assert any(not torch.equal(p,q) for p,q in zip(x(state,u),x(state,u+.001)))
    ctrl=Control('hold_view',x,ActionDynamics21(skill))
    assert torch.equal(ctrl(state,u)[0],x(state,u)[0]) and not ctrl(state,u)[1].any()
    with torch.no_grad():
        a1,a2=assess.comparison(a,x,fit.PandaFK(),w)
        assert a1.shape==(2,5) and a2.shape==(2,9)
    with pytest.raises(ValueError):fit.validate([replace(parts[0],draw=8)]+parts[1:],expected,skill)
    with pytest.raises(ValueError):fit.validate([replace(parts[0],record=replace(parts[0].record,slot='foreign'))]+parts[1:],expected,skill)


def test_blind_identification_is_also_masked():
    torch.manual_seed(110)
    h=torch.randn(90,5,9)*.001
    u=torch.randn(90,9)*.001
    target=h[:,-1]+.12*(u-h[:,-1])
    def params(command,blind):
        m=Response(0,blind).initialize(h,h[:,-1],command,target,torch.ones(90),1.e-6,3)
        return [m.arm,m.finger,m.arm_local,m.finger_local]
    for a,b in zip(params(u,True),params(u.flip(0),True)):assert torch.equal(a,b)
    assert all(not torch.equal(a,b) for a,b in zip(params(u,False),params(u.flip(0),False)))
    with pytest.raises(ValueError):Response(2)


def test_paired_rule_weights_parents_and_vetoes_one_bad_seed():
    draws=np.repeat(d.HELD,[10,1,1,1])
    r=np.ones((len(draws),5),bool)
    other=r.copy()
    other[:,1:]=False
    scores={'old':other,**{f'corrected-{j}':r for j in (1,2,3)}}
    assert assess.compare(scores,draws,'old',[1,2,3])['favorable']
    scores['corrected-1']=other
    test=assess.compare(scores,draws,'old',[1,2,3])
    assert test['mean']>0 and not test['favorable']
    scores['corrected-1']=r
    scores['old']=r.copy()
    scores['old'][:10,1]=False
    test=assess.compare(scores,draws,'old',[1,2,3])
    assert test['mean']==.25 and not test['favorable']
    with pytest.raises(ValueError):assess.compare(scores,draws*0+8,'old',[1,2,3])


def test_readout_has_no_privileged_or_future_argument():
    a,s=segment()
    w=d.data.windows(a,[(s,0)],9)
    with pytest.raises(TypeError):Response(0)(w.initial,w.issued[:,0],layout='IO')
    with pytest.raises(TypeError):Response(0)(w.initial,w.issued[:,0],post=w.q)
    with pytest.raises(ValueError):replace(s,data=dict(s.data,oracle=s.data['event']))
    with pytest.raises(ValueError):assess.measure(0,a,[s],d.cfg(),{})
