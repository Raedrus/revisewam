"""Synthetic boundary and reporting cases. No evaluation files."""
import pytest
import numpy as np
from training.revision_selective.protocol import ARMS,FIXED,COMMANDS,ROUTES
from training.revision_selective.results import reduce_scene
from training.revision_selective.audit import exclusive


def test_paired_accounting():
    def rec(c):
        return dict(choices={"weighted":c},code=[[0.]*4]*3,transport=[1.]*3,
                    weighted=[float(x==c) for x in COMMANDS])
    j=dict(scene_id="test",block=0,reset=0,regime="IO_4")
    trials=[dict(scene="test",rep=r,command=c,seated=int(c==32),arrived=1,released=1,
                 status="seated" if c==32 else "failed",trial=str((r,c))) for r in range(3) for c in COMMANDS]
    arms={k:rec(FIXED.get(k,12 if k=="matched_knn" else 32)) for k in ARMS}
    tags=("0","1","2")
    packet=dict(arms={s:arms for s in tags},routing=dict(accepted=False,practice=.1,archive=.05,
        seeds={s:dict(loss=[0.,1.,1.],routes=dict.fromkeys(ROUTES,"v3")) for s in tags}))
    cells,events=reduce_scene(j,trials,packet,[None]*3)
    assert len(events)==162
    assert all(x["loss"]==0 and x["exposed"]==x["saved"]==3 for x in cells)
    assert all(x["hit"] is None for x in events if x["arm"]=="observed")
    with pytest.raises(ValueError):
        reduce_scene(j,trials[:-1],packet,[None]*3)


def test_exclusive_distinct_draws():
    a=np.ones(3)
    b=np.zeros(3)
    data=dict(draw=1,source="primary",primary=a,v3=b,matched_knn=b)
    result=exclusive([data,data,data|dict(draw=2,matched_knn=a),data|dict(draw=3,source="v3")])
    assert result["primary"]==dict(taken=[1],available=[1,3])
