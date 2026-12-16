import torch
from training.revision_v22 import temporal_jaw as j
from training.revision_v22.lip_launch import missing


def test_phase_mass_and_timing():
    assert not missing(j)
    w=j.weights(10,15)
    assert torch.allclose(torch.stack([w[:2].sum(),w[2:10].sum(),w[10],w[11:].sum()]),torch.full((4,),.25))
    assert torch.allclose(j.weights(None,100),torch.full((100,),.01))
    commands=torch.tensor([.002,.012,.04,.002])[:,None].repeat(1,3)
    a=j.metrics(commands,torch.tensor([.002,.04,.04,.04]),torch.tensor([.023,.023,.04,.08]),1)
    assert a['first']==2 and a['kind']=='missed' and a['partial'] and a['reclosure']==1


def test_feature_denials_and_member_separation():
    b=torch.randn(5,3)
    s=torch.randn(5,3)
    q=torch.rand(5)
    prev=torch.rand(5)
    assert torch.equal(j.features(b,s,q,prev,'no_motion'),j.features(b,s+1,q,prev,'no_motion'))
    assert torch.equal(j.features(b,s,q,prev,'no_previous'),j.features(b,s,q,prev+1,'no_previous'))
    t=torch.randn(3,5)
    c,_=j.decode(j.features(b,s,q,prev,'combined'),t)
    b[:,0]+=2
    d,_=j.decode(j.features(b,s,q,prev,'combined'),t)
    assert torch.equal(c[:,1:],d[:,1:])
    assert c.min()>=.002 and c.max()<=.040001
