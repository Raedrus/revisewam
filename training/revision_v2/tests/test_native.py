import numpy as np
import pytest
from training.revision_v2.rgb import RawStream,read_native


def test_lossless_rgb(tmp_path):
    src=np.random.default_rng(54).integers(0,256,(960,1280,3),dtype=np.uint8)
    wrist=src[:,::-1]
    mux=RawStream(tmp_path)
    for t in (0,3,5):
        mux.add(t,src,wrist)
    mux.finish()
    assert all(np.array_equal(a,src) and np.array_equal(b,wrist)
               for t,a,b in read_native(tmp_path,[0,3,5]))
    with pytest.raises(ValueError):
        list(read_native(tmp_path,[0,3,6]))
