from dataclasses import replace
import numpy as np
import torch
import pytest
from training.revision_v22 import coord_data as d,coord_fit as f,coord_learn as l,coord_metrics as m
from training.revision_v22.release_actor import ReleaseActor
from training.revision_v22.lip_launch import missing

def dataset(demo):
    rows=[]
    for group in ('a','b','c','d'):
        for arm in (('demo',) if demo else ('prompt','delayed')):
            n=12
            mask=torch.zeros(n,8,dtype=torch.bool)
            mask[:,0]=True
            events=torch.full((n,8),-100,dtype=torch.long)
            events[:,0]=0
            phase=torch.arange(n)//4
            events[-1,0]=1
            if arm=='delayed':
                phase[-1]=6
                events[-1,0]=2
                mask[-1,0]=False
            x=dict(b=torch.rand(n,3,64),frame=torch.randn(n,6)*.01,pinv=torch.randn(n,7,6)*.1,
                   phase=phase,events=events,mask=mask,chunk=torch.rand(n,8,8)*.001,
                   j=torch.rand(n,6,7),opened=torch.zeros(n),prior=torch.randn(n,3,8)*.001,
                   old_event=torch.randn(n,3,3))
            rows.append((group+arm,group,arm,x))
    return d.collect(rows,[])


def test_draws_hold_both_arms_and_all_censored_states_out():
    for module in (d,f,l,m):assert not missing(module)
    cache=dataset(False)
    cfg=dict(f.load(f.PLAN),steps=32)
    for name in ('paired','prompt_only'):
        ids=l.samples(cache,21341,cfg,held='b',mode=name)
        assert ids.shape==(32,144)
        assert torch.equal(ids,l.samples(cache,21341,cfg,held='b',mode=name))
        seen=[]
        for s in cache.segments:
            occurrences=((ids>=s.begin)&(ids<s.end))
            if s.parent=='b' or (name=='prompt_only' and s.arm=='delayed'):
                assert not occurrences.any()
            else:assert occurrences.any()
        for group in ('a','c','d'):
            v=sum(((ids>=s.begin)&(ids<s.end)).long() for s in cache.segments if s.parent==group)
            assert (v.sum(1)==48).all()
    with pytest.raises(ValueError):l.samples(cache,1,cfg,held='x')


def test_aborts_do_not_teach_arms_and_skills_remain_frozen():
    net=ReleaseActor().eval().requires_grad_(False)
    cfg=dict(f.load(f.PLAN),steps=2)
    learner=dataset(False)
    model,params=l.initialize(net,cfg)
    assert {k for k,v in model.named_parameters() if v.requires_grad}==set(l.NAMES)
    idx=torch.where(learner.x['phase']==6)[0]
    loss=l.loss(model,learner.x,0,idx,False)
    loss.backward()
    assert model.event.weight.grad.abs().sum()>0
    assert model.motor.weight.grad.abs().sum()==0
    assert model.memory.weight_hh_l0.grad is None
    trained=l.fit(net,0,21341,dataset(True),learner,'a','paired',cfg)
    assert not torch.equal(trained.event.bias,net.event.bias)
    assert not torch.equal(trained.motor.bias,net.motor.bias)
    with torch.no_grad():trained.memory.weight_hh_l0[3,1]+=1
    with pytest.raises(ValueError):l.fixed(trained,net)


def test_metric_requires_a_decision_at_the_first_measured_departure():
    a=np.zeros((7,8))
    a[3:,7]=.04
    j=np.zeros((7,6,7))
    e=np.zeros((7,3))
    e[:,0]=1.
    e[5,2]=3.
    phase=np.array([0,0,0,1,1,6,-1])
    before=m.measure(a,e,a,j,phase,np.zeros(7),None)
    assert before['correct_abort'] and not before['premature'] and before['first_open']==3
    e[4,1]=3.
    after=m.measure(a,e,a,j,phase,np.zeros(7),None)
    assert not after['correct_abort'] and after['premature']
    assert m.average(['x','x','x','y'],[1.,1.,1.,0.])==.5


def test_abort_tie_has_priority_and_score_does_not_enter_features():
    assert d.decision(torch.zeros(1,3)).item()==2
    x=dataset(False).x
    model=ReleaseActor().eval().requires_grad_(False)
    orig=d.predict(model,x,0,slice(0,2))
    for k in ('events','phase','mask','chunk','old_event','prior'):x[k].fill_(1)
    replay=d.predict(model,x,0,slice(0,2))
    assert all(torch.equal(a,b) for a,b in zip(orig,replay))
