from collections import Counter
import numpy as np
import pytest
from training.revision_v21.contracts import load
from training.revision_v21 import handoff,handoff_fit,foreground
from training.revision_v21.handoff_repair import PLAN,ROLES,assign,disturbance
from training.revision_v21.foreground_study import learner,BUNDLE


def test_study_isolation():
    orig=(handoff_fit.BUNDLE,handoff.windows)
    with learner():
        assert handoff_fit.BUNDLE==BUNDLE and handoff.windows is foreground.windows
        assert orig[0]!=BUNDLE
    assert orig==(handoff_fit.BUNDLE,handoff.windows)
    cfg=load(PLAN)
    rows=assign(cfg,set())
    assert Counter(r["role"] for r in rows)=={ROLES[0]:32,ROLES[1]:64}
    assert len(set(tuple(r["jitter"]) for r in rows))==24
    assert {r["sign"] for r in rows if r["role"]==ROLES[0]}=={0}
    for r in rows[32:]:
        siblings=[x for x in rows if x["group"]==r["group"]]
        assert Counter(x["sign"] for x in siblings)=={-1:2,1:2}
    with pytest.raises(ValueError):
        assign(cfg,{tuple(rows[1]["jitter"])})


def test_displacement_bounded_signed_only():
    cfg=load(PLAN)
    q=np.array([-.3,0.,0.,-1.,0.,1.,0.,.012,.012],np.float32)
    for sign in (-1,1):
        rows=np.stack([disturbance(q,q,i,sign,cfg) for i in range(1,25)])
        assert np.allclose(rows[:,1:],q[1:])
        assert np.allclose(rows[14:,0],q[0]+sign*.05)
        assert (sign*np.diff(rows[:,0])>=0).all()
        with pytest.raises(ValueError):
            disturbance(q,q,25,sign,cfg)
    with pytest.raises(ValueError):
        disturbance(q,q,1,0,cfg)
