import numpy as np
import torch
import pytest
from training.revision_v21.access import FirstAttempt,a_gain,b_gain,timing_effect,switch_reason
from training.revision_v21.bridge import EventBridge21,advance,regions,timing_loss
from training.revision_v21.tests.test_rollout import world


def test_jump_and_disjoint_windows():
    a,_,_,s=world(2)
    m=EventBridge21(2)
    r=m(s)
    duration=torch.tensor([0,2,21],dtype=torch.long)
    record=m.decode(r["features"],duration,0)
    h,inp,valid=advance(a[0],s.actor[:,0,:40],record["knots"],duration)
    assert torch.equal(h[0],s.actor[0,0,:40]) and valid.sum()==23
    for i in [1,2]:
        _,end=a[0].memory(inp[i:i+1,:duration[i]],s.actor[i,0,:40][None,None])
        assert torch.allclose(end[0,0],h[i],atol=1.e-6)
    h.sum().backward()
    assert m.skip[-1].weight.grad.abs().sum()>0
    x=torch.zeros(3,2,35)
    x[0,0,10]=1.
    x[0,1,13]=2.
    x[1,1,34]=1.
    assert regions(x,[34,19,17])==[[(0,5,14),(1,14,17)],[],[]]
    assert timing_loss(x,torch.full((3,2),-1))==0


def test_forecast_contrast():
    y=np.arange(48,dtype=float).reshape(12,4)
    p=y*0
    y[-1]=np.nan
    data=a_gain(y,p,y,y[:3],[str(i//3) for i in range(12)],[[i%3,13] for i in range(12)])
    assert data["paired_action"]["groups"]==4 and data["within_intent"]["estimate"]>0
    assert data["visible"]==11 and data["total"]==12
    truth=np.array([[1.,1.,1.,1.],[0.,np.nan,np.nan,0.]])
    r=b_gain(truth,np.ones((2,4)),np.zeros((2,4)),["a","b"])
    assert r["seating"]["gain"]["estimate"]==-1. and r["joint"]["gain"]["estimate"]==0.


def test_switch_must_execute():
    r=switch_reason([.61,.55,.95],[.47,.58,.95],[True,True,False])
    assert r["strict"] and r["margin"]==pytest.approx(.06) and r["differential"]==pytest.approx(.17)
    def arm(k,values):
        return [FirstAttempt(str(i//2),str(i),k,"f",k,v,(k,),i%2>0,1) for i,v in enumerate(values)]
    x=arm("reset",[False,True,True,True])
    y=arm("lift",[False,True,None,False])
    d=timing_effect(x,y)
    assert d["n"]==4 and d["no_entry"]==[2,2] and d["unknown"]==[0,1] and d["wins"]==2
    with pytest.raises(ValueError):
        timing_effect(x,y[:-1])
