from copy import deepcopy
import pytest
from training.revision_v2.contracts import load
from training.revision_v21.contrast_collect import allocate,PLAN
from training.revision_v21.contrast_analysis import contrast


def cases():
    cfg=load(PLAN)
    rows=allocate(cfg,set())
    for r in rows:
        won=r["goal"][0]==(-12 if r["layout"]=="OI" else 12)
        r.update(matched=True,status="withdrawn",**{k:True for k in "LCADOHW"},Y=won,S=won)
    return cfg,rows


def test_duplicate_reversal_requires_repeats_and_independent_parents():
    cfg,rows=cases()
    z=contrast(rows,cfg)
    assert len(z["menus"])==32 and len(z["repeats"])==16
    assert all(r["repeated_io_oi"]==[[12,-12]] for r in z["repeats"])
    assert all(r["headroom"] and r["geometry"] for r in z["families"].values())
    for r in rows:
        if r["replicate"] and r["draw"]>0:
            r["matched"]=False
    z=contrast(rows,cfg)
    assert all(not r["headroom"] for r in z["families"].values())
    assert sum(bool(r["repeated_io_oi"]) for r in z["repeats"])==4
    with pytest.raises(ValueError):
        contrast(rows[:-1]+[rows[0]],cfg)


def test_unknown_center_and_withheld_release_do_not_answer_geometry():
    cfg,rows=cases()
    for r in rows:
        if r["goal"][0]==0:
            r["Y"]=None
        if not r["Y"]:
            r.update(W=None,S=None,O=False)
    z=contrast(rows,cfg)
    for sub in z["families"].values():
        assert sub["complete"]==sub["rescues"]==sub["clear_misses"]==0
        assert not sub["geometry"] and not sub["headroom"]
    assert len({r["group"] for r in rows})==4
    with pytest.raises(ValueError):
        allocate(cfg,{tuple(rows[0]["jitter"])})
