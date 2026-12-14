from collections import Counter, defaultdict
import pytest
import numpy as np
from training.revision_v2.contracts import load
from training.revision_v21.boundary_sweep import assign,PLAN
from training.revision_v21.reviewer_dependence import move,mask
from training.revision_v21.inspector_rgb import SHAPE,descriptor


def test_resolution_pairing():
    rows=assign(load(PLAN),set(),np.ones((7,9)))
    groups=defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    assert len(groups)==32
    for a,b in groups.values():
        assert a["anchor"]==b["anchor"] and a["position"]==b["position"] and a["jitter"]==b["jitter"]
        assert a["layout"]==b["layout"] and a["goal"]==b["goal"]
        assert a["shim_mm"]+b["shim_mm"]==pytest.approx(3.)
        assert min(a["shim_mm"],b["shim_mm"])<1.5<max(a["shim_mm"],b["shim_mm"])
        assert abs(a["shim_mm"]-1.5)==pytest.approx(a["band_um"]*.001)
    assert set(Counter((r["layout"],r["band_um"]) for r in rows).values())=={2}
    with pytest.raises(ValueError):
        assign(load(PLAN),{tuple(rows[0]["jitter"])},np.ones((7,9)))


def test_dependence_preserves_native_orange_contour():
    x=np.empty(SHAPE,np.uint8)
    x[:]=(49,82,103)
    x[2,450:485,505:672]=(203,125,55)
    x[3,302:420,734:780]=(203,125,55)
    z=descriptor(x)
    assert z is not None and z.max()>0
    assert np.array_equal(z,descriptor(mask(x,True)))
    assert not descriptor(mask(x,False)).any()
    alter=move(x,[0],0,1)
    assert np.array_equal(alter[3],x[3])
    assert not np.array_equal(alter[2],x[2])
    with pytest.raises(ValueError):
        move(x,[0],0,2)
