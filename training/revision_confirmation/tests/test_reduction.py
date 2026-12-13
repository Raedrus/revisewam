"""Fixtures contain no simulator data."""
import pytest
import numpy as np
from training.revision_confirmation.results import reduce
from training.revision_confirmation.protocol import ARMS,FIXED,CANDIDATE,COMMANDS


def test_lost_win_included():
    def rec(k):
        cmd=FIXED.get(k,32 if k=="v3" else 12)
        action=dict(choices=dict(weighted=cmd))
        if k not in FIXED:
            action.update(transport=[.8]*3,weighted=[.8 if cmd==c else .1 for c in COMMANDS])
            if k not in ("direct_aux","direct"):
                action["code"]=[[.5]*4]*3
        return action
    j=dict(scene_id="abc",block=0,reset=1,regime="IO_4")
    scores=dict(routing=dict(accepted=True),arms={str(s):{k:rec(k) for k in ARMS} for s in range(3)})
    trials=[dict(scene="abc",trial=f"{i}-{c}",rep=i,command=c,arrived=1,released=1,status="failed",
                 seated=int((i,c) in ((0,32),(1,12)))) for i in range(3) for c in COMMANDS]
    cells,events=reduce(j,trials,scores,[None]*3)
    assert all(x[CANDIDATE]==x["v3"]==x["gain"]==x["loss"]==1 and x["possible"]==2 for x in cells)
    assert len(events)==207 and all(x["mse"] is None for x in events if x["arm"]=="direct")
    with pytest.raises(ValueError):
        reduce(j,trials[:-1],scores,[None]*3)


def test_demo_settlement():
    from training.revision_confirmation.demo import settlement
    from training.rack_skills import JAW_OPEN_M,JAW_CLOSED_M
    q=np.arange(9,dtype=np.float32)
    for jaw in (JAW_OPEN_M,JAW_CLOSED_M):
        np.testing.assert_array_equal(settlement(q,jaw),np.r_[q[:7],jaw,jaw])
