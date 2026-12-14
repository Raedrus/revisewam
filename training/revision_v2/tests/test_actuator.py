import numpy as np
import torch
from training.revision_v2.actuator import dispatch,imagine,event


def test_applied_equivalence():
    rng=np.random.default_rng(314)
    q=rng.normal(size=(300,9)).astype(np.float32)
    raw=(rng.normal(size=(300,8))*.05).astype(np.float32)
    a=np.stack([dispatch(x,y) for x,y in zip(q,raw,strict=True)])
    assert np.array_equal(a,imagine(torch.from_numpy(q),torch.from_numpy(raw)).numpy())
    assert np.all(a[:,7]==a[:,8])
    assert a[:,7].min()>=0 and a[:,7].max()<=.04


def test_abort_tie():
    assert event(np.ones(3,np.float32))==2
    assert event(np.array([1,1,0],np.float32))==1
