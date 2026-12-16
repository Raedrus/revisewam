import torch
import numpy as np
from training.revision_v21.actors import PlaceActor21
from training.revision_v2.contracts import DEST
from training.revision_v22.release_actor import ReleaseActor,predicted_frame
from training.revision_v22 import release_pose as probe


def test_no_context_means_original_actor():
    torch.manual_seed(145)
    m=ReleaseActor()
    base=PlaceActor21('P1')
    base.load_state_dict(m.state_dict(),strict=True)
    b,g,j=torch.randn(3,64),torch.randn(3,3),torch.randn(3,7,6)
    u,v,_=m.head(b,g,j,None)
    a,w,_=base.decode(b,g,j)
    assert torch.equal(u,a) and torch.equal(v,w)
    assert ((u[...,7]>=.002)&(u[...,7]<=.04)).all()


def test_entry_transform_matches_training_and_has_no_direct_actuation():
    rng=np.random.default_rng(2212)
    x=rng.normal(size=(32,6))
    model=probe.fit(x,2*x)
    ctrl=np.asarray(DEST,np.float32)
    y=predicted_frame(model,x[3],ctrl)
    assert np.allclose(y,probe.BASE+probe.predict(model,x[3:4])[0]/probe.SCALE,atol=1e-7)
    net=ReleaseActor()
    with torch.no_grad():
        for p in net.parameters():p.zero_()
    b,g,j=torch.randn(1,64),torch.randn(1,3),torch.randn(1,7,6)
    u,e,_=net.head(b,g,j,torch.tensor(y[None]))
    assert torch.count_nonzero(u[...,:7])==0 and torch.count_nonzero(e)==0
    assert (u[...,7]<.0225).all()
