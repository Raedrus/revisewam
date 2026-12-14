import numpy as np
import torch
from scipy.spatial.transform import Rotation
from training.revision_v2.state_consistency import pose,rotvec,project
from training.revision_v2.actors import SkillActor
from training.revision_v2.features import robot
from training.world_model.models_v2 import PandaFK,STATE


def test_rotations_and_kinematic_summary():
    data=np.array([[0.,0.,0.],[0.,np.pi-1e-8,0.],[-.5,.1,.1],[1e-9,0.,0.]])
    m=Rotation.from_rotvec(data).as_matrix()
    np.testing.assert_allclose(rotvec(torch.tensor(m)),data,atol=1e-10)
    q=torch.randn(64,9)
    expected=np.stack([robot(v.numpy())[0] for v in q])
    np.testing.assert_allclose(pose(PandaFK(),q),expected,atol=2e-6)


def test_state_consistency_gradients():
    branch=SkillActor(0).eval().requires_grad_(False)
    fk=PandaFK()
    x=torch.randn(8,STATE)
    u=torch.randn(8,9)
    p=torch.randn(8,STATE,requires_grad=True)
    y=project(branch,fk,x,u,p)
    assert torch.equal(y[:,:40],p[:,:40]) and torch.equal(y[:,56:64],x[:,56:64])
    assert torch.equal(y[:,52:54],p[:,71:73]/.04) and torch.equal(y[:,73:82],u)
    y.square().mean().backward()
    assert p.grad.isfinite().all()
    assert not p.grad[:,40:64].any() and not p.grad[:,73:].any()
    assert p.grad[:,:40].abs().sum()>0 and p.grad[:,64:73].abs().sum()>0
