import numpy as np
import torch
import pytest
from training.revision_v22 import onset_observer as o
from training.revision_v22.lip_launch import missing


def test_no_observation_from_the_next_or_another_sample():
    assert not missing(o)
    x=torch.arange(40).reshape(10,4)
    last=o.windows(x,8,False)
    assert torch.equal(last[0],x[:1].expand(8,4))
    assert torch.equal(last[9],x[2:10])
    assert torch.equal(o.windows(x,8,True)[3],x[3:4].expand(8,4))
    x[5:]=0
    assert torch.equal(last[:5],o.windows(x,8,False)[:5])


def test_no_credit_after_action_and_right_censor():
    assert o.outcome([.05,.55,.9],2)['kind']=='early'
    assert o.outcome([.05,.49,.9],2)['kind']=='exact'
    assert o.outcome([.1,.1],None)['kind']=='quiet'
    assert o.outcome([.1,.9],None)['kind']=='spurious'
    with pytest.raises(ValueError):o.outcome([.1,.1,.9],1)
    z=torch.tensor([[0.,0.,123.],[0.,0.,0.]])
    loss=o.nll(z,torch.tensor([[0.,1.,0.],[0.,0.,0.]]),torch.tensor([[1,1,0],[1,1,1]]).bool())
    assert abs(float(loss)-2.5*np.log(2))<1.e-5
