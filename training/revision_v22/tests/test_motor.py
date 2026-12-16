import numpy as np
import pytest
import torch
from training.revision_v2.actors import SkillActor
from training.revision_v22.motor import CarryGoal


def test_goal_extension_and_veto():
    torch.manual_seed(314)
    base=SkillActor(1).eval()
    model=CarryGoal(base)
    inputs=(torch.randn(24,64),torch.randn(24,3),torch.randn(24,7,6))
    before=base.decode(*inputs)
    for a,b in zip(before,model.decode(*inputs),strict=True):
        assert torch.equal(a,b)
    for command in ((3,0),(0,4)):
        model.set_goal(*command)
        assert not torch.equal(model.decode(*inputs)[0],before[0])
    for command in ((13,0),(0,-9),(np.nan,0)):
        with pytest.raises(ValueError):
            model.set_goal(*command)
