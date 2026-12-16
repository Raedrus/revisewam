import torch
import numpy as np
import pytest
from training.revision_v22 import coord_native as n
from training.revision_v22.lip_launch import missing


def test_normalization_is_the_only_edit():
    assert not missing(n)
    n.exact_scope()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='Exact actor arithmetic requires CUDA')
def test_native_parity_rejects_changed_previous_target():
    v=np.linspace(.002,.04,64,dtype='f').reshape(-1,4)
    expected=(torch.tensor(v,device='cuda')/.04).cpu().numpy()
    y=n.normalized(v)
    assert np.array_equal(y,np.repeat(expected[:,None],3,1))
    v[-1,-1]-=.001
    assert not np.array_equal(y,n.normalized(v))
