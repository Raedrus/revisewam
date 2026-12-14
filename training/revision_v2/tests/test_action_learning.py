import torch
import numpy as np
import pytest
from training.revision_v2.dataset import check_keys,certify
from training.revision_v2.rollout import transitions,train_step,unroll
from training.revision_v2.actors import SkillActor
from training.world_model.models_v2 import ActionDynamics,PandaFK


def segment(n,seed):
    rng=np.random.default_rng(seed)
    u=rng.normal(0,.016,size=(n,9)).astype(np.float32)
    q=np.zeros((n+1,9),np.float32)
    q[0]=[0,-.1,.01,-1.,0,.1,.01,.01,.01]
    for t in range(n):
        u[t]+=q[t]
        q[t+1]=q[t]+.4*(u[t]-q[t])
    x=np.zeros((n,83),np.float32)
    x[:,64:73]=q[:-1]
    x[1:,73:82]=u[:-1]
    x[:,82]=np.arange(n)%3
    return dict(step0_x=x,step0_u=u,step0_q1=q[1:],
        step0_e=np.arange(n,dtype=np.int64)//(n-1),step0_goal=np.zeros((n,6),np.float32))


def test_transition_data_isolation():
    data=segment(32,11)
    check_keys("A_fit",data)
    with pytest.raises(ValueError):
        check_keys("B_old_fit",data)
    for field in ("outcome","terminal","sim_state","step90","nest","teacher_action"):
        with pytest.raises(ValueError):
            check_keys("A_fit",data|{field:1})
    corrupt=data["step0_q1"].copy()
    corrupt[7,0]+=.1
    with pytest.raises(ValueError):
        check_keys("A_fit",data|dict(step0_q1=corrupt))
    with pytest.raises(ValueError):
        certify(corrupt,data["step0_x"][:,64:73],np.zeros((32,8),np.float32))


def test_no_cross_boundary_or_imagined_labels():
    data=transitions([segment(8,1),segment(9,2)],0,"cpu")
    actor=SkillActor(0)
    dyn=ActionDynamics(0)
    idx=torch.tensor([6,7,8,16])
    costs,n=unroll(dyn,actor,PandaFK(),data,idx,[1,.5,.25],(0.,0.),closed_loop=False)
    assert n.tolist()==[4,2,1]
    costs,n=unroll(dyn,actor,PandaFK(),data,idx,[1,.5,.25],(0.,0.),closed_loop=True)
    assert not n.any() and costs.sum()==0


def test_fit_predictable_one_step_effect():
    train=transitions([segment(32,i) for i in range(10)],0,"cpu")
    valid=transitions([segment(32,91)],0,"cpu")
    cfg=dict(lr=.003,weight_decay=.0001,step_updates=100,rollout_updates=2,
        batch_windows=64,step_weights=[1,.5,.25],match_tolerance=[.0001,.00002])
    actor=SkillActor(0)
    model,report=train_step(0,actor,train,valid,cfg,1971)
    errors=report["validation"]
    assert errors["prediction"]["arm_mae_mrad"]<.65*errors["persistence"]["arm_mae_mrad"]
    assert not any(a.grad is not None for a in actor.parameters())
    m=ActionDynamics(0)
    m.calibrate(train.x,train.u,train.g,train.b,train.remaining>1,train.q,train.tip,train.gap,blind=True)
    a=m(valid.x,valid.u,valid.g)
    b=m(valid.x,valid.u+.1,valid.g)
    assert torch.equal(a["state"][:,:73],b["state"][:,:73])
