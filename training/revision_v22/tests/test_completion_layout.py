import torch
import numpy as np
from training.revision_v22 import completion_layout as layout
from training.revision_v22 import coord_data as data
from training.revision_v2.features import robot
from training.revision_v22.lip_launch import missing


def test_reference_uses_native_layout_without_changing_values(monkeypatch):
    assert not missing(layout)
    raw=torch.from_numpy(robot(np.zeros(9,np.float32))[2])
    state=dict(pinv=torch.stack([raw*3,raw]),b=torch.zeros(2,3,64),frame=torch.ones(2,6))
    cache=data.Cache(state,(),0,())
    def accept(models,readout,one,i):
        assert i==0 and torch.equal(raw,one.x['pinv'][i])
        assert raw.stride()==one.x['pinv'][i].stride()
        return 11
    monkeypatch.setattr(layout,'original',accept)
    assert layout.reconstructed(None,None,cache,1)==11
    assert cache.x['pinv'][1].is_contiguous()
