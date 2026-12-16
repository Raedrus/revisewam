import torch
from training.revision_v22 import timing_study as t
from training.revision_v22.lip_launch import missing


def test_first_independent_request_only():
    assert not missing(t)
    y=torch.tensor([[.002,.04,.04,.04],[.002,.002,.04,.04],[.002,.002,.002,.002]])
    valid=torch.tensor([[1,1,1,1],[1,0,1,1],[1,1,0,0]]).bool()
    m=t.onset_mass(y,valid)
    assert torch.equal(m,torch.tensor([[.5,.5,0,0],[0,0,1.,0],[.5,.5,0,0]]))
    assert not m.requires_grad


def test_echo_gets_no_timing_credit():
    y=torch.tensor([[.002,.04,.04,.04],[.002,.002,.04,.04],[.002,.002,.002,.002]])
    valid=torch.ones_like(y,dtype=torch.bool)
    echo=torch.cat([y[:,:1],y[:,:-1]],dim=1)
    x=dict(truth=y,valid=valid,active=valid,opened=~valid)
    scores=t.timing(x,((echo-.02)*1000).unsqueeze(-1).expand(-1,-1,3))
    assert scores['exact']==0 and scores['requests']==2 and scores['missed']==2


def test_no_credit_for_deferred_release_or_missing_switch():
    y=torch.tensor([[.002,.04,.04]]*3)
    valid=torch.ones_like(y,dtype=torch.bool)
    x=dict(truth=y,valid=valid,active=valid,opened=~valid)
    z=torch.tensor([[-20.,20.,20.],[20.,20.,20.],[-20.,-20.,-20.]])
    scores=t.timing(x,z[...,None].expand(-1,-1,3))
    assert [scores[k] for k in ('early','exact','missed','suppressed')]==[1,1,1,1]


def test_masked_shortfall_and_weakest_member():
    y=torch.tensor([[.002,.04,.04]])
    valid=torch.tensor([[True,True,False]])
    mass=t.onset_mass(y,valid)
    cfg=dict(margin=5.,margin_weight=.5)
    z=torch.tensor([[[-10.,-10.,-10.],[10.,10.,10.],[0.,0.,0.]]])
    best=t.objective(y,mass,mass,z,cfg,True)
    z[0,-1]=-20.
    assert t.objective(y,mass,mass,z,cfg,True)==best
    z[0,1,0]=0.
    assert t.objective(y,mass,mass,z,cfg,True)>best
