import numpy as np
import torch
import pytest
from training.revision_v21.router import Attempt,Option,Future,Dispatcher,decide
from training.revision_v21.planner import remaining,success,backup,intents
from training.revision_v21.belief import ProgressBelief21,Consequences21,transition_loss
from training.revision_v21.capability import calibrate


def test_behavior_is_not_a_successor_table():
    a=Attempt(3,Option("CARRY"),(155,160,0))
    menu=[Option("CARRY",resume=True),Option("PLACE"),Option("GRASP",(-12,13))]
    def query(order):
        return decide("same observation",a,menu,lambda b,o:None,
             lambda b,o:[Future(0.,0.,1.,0.,order[o.skill])],lambda b,n:b,"a"*64,"b"*64)
    p=query({"CARRY":.9,"PLACE":.2})
    q=query({"CARRY":.2,"PLACE":.9})
    assert p.outcome=="CARRY" and q.outcome=="PLACE" and p.available==q.available==(True,True,False)
    assert p.attempt==q.attempt and p.observation==q.observation


def test_ledger_one_command(tmp_path):
    a=Attempt(5)
    d=Dispatcher(tmp_path,"b"*64,a)
    def request(options,refused=None):
        return decide(None,d.attempt,options,lambda b,o:refused,lambda b,o:[Future(.2,.8,0,.8,None)],
                lambda b,n:1.,"a"*64,"b"*64)
    calls=[]
    def propose(o,m):
        calls.append((o.skill,m))
        return np.zeros(8,np.float32),np.array([1,0,0],np.float32),len(calls)
    q=np.array([0,0,0,-1,0,.6,0,.02,.02],np.float32)
    first=request([Option("CARRY")])
    assert d.issue(first,"a"*64,q,propose) is not None
    with pytest.raises(ValueError):
        d.issue(first,"a"*64,q,propose)
    d.observe(released=False,failed=False,terminal=False)
    d.issue(request([Option("CARRY",resume=True)]),"a"*64,q,propose)
    d.observe(released=False,failed=False,terminal=False)
    d.issue(request([Option("PLACE")]),"a"*64,q,propose)
    assert calls==[("CARRY",None),("CARRY",1),("PLACE",None)]
    d.observe(released=True,failed=False,terminal=False)
    refusal=request([Option("GRASP",(12,13)),Option("PLACE")])
    assert refusal.outcome=="ABSTAIN"
    assert d.issue(refusal,"a"*64,q,propose) is None and len(calls)==3
    assert len(list(tmp_path.glob("*proposal.json")))==3


def test_no_double_count():
    t=torch.tensor([[.9,.5,.8],[.1,.5,.8]])
    place=torch.tensor([[.7,.6,.5],[.7,.6,.5]])
    assert torch.allclose(remaining(place,1),torch.tensor([.3,.3]))
    assert torch.allclose(remaining(place,2),torch.tensor([.5,.5]))
    u=success(t,place,torch.ones(2),torch.zeros(2),risk=.9)
    assert u[0]>u[1] and u.max()<0
    x=backup(torch.tensor([[0.,1.,0.],[1.,0.,0.]]),remaining(place,1),torch.ones(2),torch.zeros(2),torch.ones(2))
    assert torch.allclose(x,torch.tensor([.30,0.]))
    assert len(intents(42))==16 and len(intents())==4 and intents(42)==intents(42)


def test_grouped_capability_limit():
    def fit(n):
        return calibrate([.8]*2*n,[0.]*2*n,[True]*2*n,[i//2 for i in range(n*2)],.05,0.)
    assert np.isinf(fit(16).cutoff) and not fit(16).admitted(1.,0.,0.)
    assert fit(19).rank==19 and fit(19).admitted(.9,0.,0.)


def test_unsupported_options_get_no_gradient():
    m=ProgressBelief21()
    obs=[torch.rand(2,5,*shape) for shape in [(4,384),(5,9),(9,),(5,)]]
    valid=torch.zeros(2,5,5,dtype=torch.bool)
    b=m(*obs,valid)["belief"]
    obs[-1].fill_(float("nan"))
    assert torch.equal(m(*obs,valid)["belief"],b)
    assert torch.allclose(b[:,0],m(*(x[:,:1] for x in obs),valid[:,:1])["belief"][:,0],atol=1e-6)
    y=Consequences21()(b[:,-1],torch.rand(2,3,10))
    for v in y.values():
        v.retain_grad()
    applied=torch.tensor([[1,0,0],[0,1,0]],dtype=torch.bool)
    cost=transition_loss(y,applied,torch.rand(2,3,64),torch.zeros(2,3,dtype=torch.long),torch.ones(2,3))
    sum(cost.values()).backward()
    for k in ("next","exit_logits","feasibility"):
        assert y[k].grad[~applied].count_nonzero()==0
