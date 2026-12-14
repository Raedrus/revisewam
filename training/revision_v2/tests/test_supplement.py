from itertools import product
import numpy as np
import pytest
from training.revision_v2.cohorts import ownership
from training.revision_v2.skill_audit import opening_log
from sim.revisewam_v2.preparation import settings


def test_ownership_separates_descendants():
    parent=dict(slot="a",jitter=[1,2,3],role="fit",group="1",goal=[0,13])
    sibling=parent|dict(slot="b")
    assert len(ownership([parent,sibling]))==1
    for variant in (dict(role="valid"),dict(group="2"),dict(slot="a"),dict(jitter=[0,0,0])):
        with pytest.raises(ValueError):
            ownership([parent,sibling|variant])


def test_gap_and_height():
    from training.revision_isolation.collect import geometry
    pick=[1.2,-.65,3.2]
    for mode,gap in product(("flat2","raised"),(4,16)):
        g=settings(pick,mode,gap)
        original=geometry(pick,dict(mode=mode,gap=gap))
        for k in g:
            np.testing.assert_allclose(g[k],original[k],rtol=0,atol=1e-12)
        assert np.isclose(np.linalg.norm(np.subtract(g["tab"][:2],g["stop"][:2]))-.055,gap/1000)
    assert settings(pick,"free",None)["tab"][2]==.008


def test_opening_requires_temporal_agreement():
    u=np.zeros((6,9))
    q=np.zeros((7,9))
    m=dict(q=q,targets=u,stage=np.full(6,2))
    u[2:,7:]=.04
    q[1,7:]=.04
    assert opening_log(m)["measured"] is None
    q[4:,7:]=.04
    assert opening_log(m)["measured"]==3 and opening_log(m)["held_open"]
    q[-1,7:]=.002
    assert not opening_log(m)["held_open"]
