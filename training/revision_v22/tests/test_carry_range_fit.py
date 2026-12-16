import numpy as np
import pytest
from training.revision_v22 import carry_range_fit as f,carry_range_model as m


def test_hull_cannot_combine_unseen_corners():
    a=np.array([[0.,0.],[-4.5,0.],[0.,7.5]])
    limits=m.local_constraints(np.zeros(4),np.zeros((6,4)),np.repeat([0,1],3),np.vstack([a,a]),1.)
    u=m.project(np.array([-4.5,7.5]),limits,-9.)
    assert abs(u[0]-9)<=12 and -u[0]/4.5+u[1]/7.5<=1.000001
    assert m.local_constraints(np.zeros(4),np.zeros((3,4)),np.zeros(3),a,1.) is None
    assert m.project(np.array([-9.,3.]),limits,-12.,True).tolist()==[0.,0.]


def test_signed_response_and_replica():
    rng=np.random.default_rng(17)
    u=np.tile([[0.,0.],[-4.5,0.],[0.,7.5],[-4.5,7.5]],(18,1))
    x=rng.normal(size=(len(u),4))
    prior=rng.normal(size=u.shape)
    gain=np.array([[.93,-.46],[-.01,.61]])
    y=np.c_[prior+u@gain.T,np.ones(len(u))]
    b,ok=f.fit_block(x,prior,u,y,np.repeat(np.arange(18),4))
    assert ok and np.max(abs(b[-2:,:2].T-gain))<.001
    u[0,0]=4.6
    with pytest.raises(ValueError):f.fit_block(x,prior,u,y,np.repeat(np.arange(18),4))


def test_same_authority_and_disjoint_prior():
    actions=np.tile([[0.,0.],[-4.5,0.],[0.,7.5],[-4.5,7.5]],(2,1))
    beta=np.vstack([np.zeros((5,2)),np.eye(2)])
    config=dict(original=beta,coefficient=beta,original_support=np.zeros((4,4)),
                support=np.zeros((8,4)),commands=actions,radius=1.,block=np.repeat([1,2],4))
    def call(arm,x):return m.propose(config,np.array([15.,-25.]),x,-10.,arm)
    for arm in ('both','prior_same_support','x'):
        assert call(arm,np.ones(4))['reason']=='outside_prior_support'
        u=call(arm,np.zeros(4))['extra']
        assert abs(u[0]-10.)<=12 and u[1]==(0 if arm=='x' else 7.5)
    assert call('both',np.zeros(4))==call('prior_same_support',np.zeros(4))
