from types import SimpleNamespace
import numpy as np
import pytest
import torch
from training.revision_v2.contracts import DEST
from training.revision_v21.invocation import START,CONTINUE
from training.revision_v22.release_bank import OpticalP1,bind
from training.revision_v22 import release_pose,release_bank_worker


def test_reference_scope_and_semantics():
    obs=np.array([-8.,1.,-11.,2.,-5.,0.])
    x=np.arange(60,dtype=float).reshape(10,6)
    model=release_pose.fit(x,x)
    original=OpticalP1().requires_grad_(False).eval()
    base=SimpleNamespace(actors=[[],[],[original]])
    packet=SimpleNamespace(stage=2,tick=4,observed=4,goal=np.array(DEST,np.float32))
    b,g,inv=torch.randn(1,64),torch.randn(1,3),torch.randn(1,7,6)
    with pytest.raises(ValueError):original.decode(b,g,inv)
    assert len(bind(base,packet,START,obs,model))==48
    assert original.locked is None
    member=base.actors[2][0]
    u,e,m=member.decode(b,g,inv)
    expected=original.head(b,g,inv,member.locked)
    assert m is None and torch.equal(u,expected[0]) and torch.equal(e,expected[1])
    with pytest.raises(ValueError):bind(base,packet,CONTINUE,obs,model)
    with pytest.raises(ValueError):bind(base,packet,START,obs,model)
    with pytest.raises(ValueError):release_bank_worker.parse(b'future')
