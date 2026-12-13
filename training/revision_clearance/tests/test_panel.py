import copy

import pytest

from training.revision_clearance.panel import Panel, passes, check_fixed
from training.revision_qualification.protocol import check_history


def test_paired_starts(tmp_path):
    study=Panel()
    schedule=study.schedule()
    assert schedule==study.schedule()
    assert schedule["count"]==18
    check_history(schedule,[])
    for reset in range(3):
        jobs=[j for j in schedule["scenes"] if j["reset"]==reset]
        assert len(jobs)==2 and jobs[0]["reset_jitter"]==jobs[1]["reset_jitter"]
        assert {j["body_mm"] for j in jobs}=={104,154}
        assert all(j["lip_mm"]==-12 and j["guide_mm"]==[38,38] and
                   j["repeat"]==(reset==2) and sorted(j["order"])==[-12,12,32] for j in jobs)
    fake=tmp_path/"old.json"
    fake.write_text('{"scene_id":"'+jobs[0]["scene_id"]+'"}')
    with pytest.raises(ValueError):
        check_history(schedule,[fake])


def test_repeat_required():
    def gate(*values):
        return passes([dict(reversal=x) for x in values])
    assert gate(True,False,True)
    assert not gate(True,True,False)
    assert not gate(False,False,True)
    assert not gate(True,True)


def test_unintended_change():
    a={"Body":{"center":[0,0,0],"size":[.154,.078,.007],"color":[.24,.35,.44]},"Guide":[1]}
    b=copy.deepcopy(a)
    b["Body"]["size"][0]=.104
    check_fixed([a,b])
    b["Guide"]=[2]
    with pytest.raises(ValueError):
        check_fixed([a,b])


def test_replication_disjoint_and_conditional():
    from training.revision_clearance.replicate import Replication
    from training.revision_qualification.protocol import identities
    previous = Panel().schedule()
    fresh = Replication().schedule()
    assert fresh == Replication().schedule()
    for old, new in zip(identities(previous), identities(fresh), strict=True):
        assert old.isdisjoint(new)
    assert fresh["count"] == 18
    for block in range(3):
        jobs = [j for j in fresh["scenes"] if j["reset"] == block]
        assert sorted(j["body_mm"] for j in jobs) == [104, 142]
        assert jobs[0]["reset_jitter"] == jobs[1]["reset_jitter"]
        x,y,yaw = jobs[0]["reset_jitter"]
        assert -3.33 <= x <= -2.97 and abs(y) <= 5 and -5.25 <= yaw <= -.65
