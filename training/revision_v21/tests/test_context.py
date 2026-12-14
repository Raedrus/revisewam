import numpy as np
import pytest
from training.revision_v21.review_context import protect,BOXES
from training.revision_v21.context_shadow import metrics
from training.revision_v21.projection_probe import hypotheses,summaries
from training.revision_v21.visibility import observed_hold


def test_preserve_shape():
    empty=np.full((960,1280,3),100,np.uint8)
    full=empty.copy()
    full[200:256,700:860]=190
    full[280:400,720:780]=[237,153,65]
    full[301:336,739:749]=12
    full[402:405,740:760]=72
    before=full.copy()
    z,info=protect(empty,full,BOXES[1],8)
    assert np.array_equal(z[280:405,720:780],before[280:405,720:780])
    assert np.array_equal(before,full)
    assert info["changes_removed"]==56*160
    assert not np.any(z[200:256,700:860]!=100)
    with pytest.raises(ValueError):
        protect(empty,empty,BOXES[1],8)


def test_uncertainty_never_disappears():
    rows=[dict(reference=a,calls={"8":dict(call=b)}) for a in "smu" for b in "smu"]
    d=metrics(rows,"8")
    assert (d["n"],d["known"],d["abstained"],d["positive"],d["negative"])==(9,4,3,3,3)
    assert d["false_seats"]==1 and d["unresolved_seats"]==1 and d["called_positive"]==3


def test_obscured_views_are_not_measurements():
    im=np.zeros((960,1280,3),np.uint8)
    q=np.tile(np.array([.1,.1,.1,-1.,.1,1.5,.1,.012,.012],np.float32),(5,1))
    assert observed_hold(im,im,q) is None
    p=hypotheses(im,im,q)
    assert not any(v["stable"] for v in p.values())
    r=summaries([dict(images=True,predictions=p,tests={}),dict(images=False,tests={})])
    assert r["common"]==0 and r["arrivals"]==1 and r["n"]==2
    assert all(v["issued"]==v["consistent"]==0 and v["median_px"] is None for v in r["estimates"].values())
