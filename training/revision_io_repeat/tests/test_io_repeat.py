import pytest
import torch
from training.revision_io_repeat.study import Repeat,COMMANDS,decision,event,N,LOCAL,read,SOURCE,ORIGINAL
from training.revision_io_repeat.report import nearest,strict


def test_schedule():
    jobs=Repeat().schedule()["scenes"]
    prior=next(j for j in read(SOURCE/"manifest.json")["scenes"] if j["scene_id"]==ORIGINAL)
    assert jobs==Repeat().schedule()["scenes"] and len(jobs)==N+LOCAL
    assert len({t for j in jobs for t in j["branches"].values()})==48
    assert len({tuple(j["reset_jitter"]) for j in jobs})==16
    for j in jobs:
        assert j["layout"]=="IO" and j["side"]=="right" and j["stop_gap_mm"]==.8
        assert j["guide_mm"]==[24,35] and j["pickup_condition"]=="close"
        assert sorted(j["order"])==list(COMMANDS)
        center=[0]*3 if j["reset"]<N else prior["reset_jitter"]
        bounds=(2.,3.,4.) if j["reset"]<N else (.15,.4,.4)
        assert all(abs(v-u)<=b for v,u,b in zip(j["reset_jitter"],center,bounds,strict=True))


def row(i=0):
    return dict(reset=i,status=["failed","seated","failed"],
                outcomes=[dict(arrived=True) for _ in COMMANDS],
                traces=[dict(released=v) for v in (False,True,True)])


@pytest.mark.parametrize("index,status",[(0,"seated"),(1,"failed"),(2,"seated"),(2,"partial_seat")])
def test_exclude_ambiguous_wins(index,status):
    r=row()
    assert event(r)
    r["status"][index]=status
    assert not event(r)


def test_require_arrival_and_release():
    for k in range(3):
        r=row()
        r["outcomes"][k]["arrived"]=False
        assert not event(r)
    for k in (1,2):
        r=row()
        r["traces"][k]["released"]=False
        assert not event(r)


def test_no_pooling_or_single_half():
    rows=[row(i) for i in range(N+LOCAL)]
    for j in rows[N//2:N]:
        j["status"][2]="seated"
    assert decision(rows)==dict(broad=list(range(1,7)),local=list(range(1,5)),repeatable=False)
    rows[N-1]=row(N-1)
    assert decision(rows)["repeatable"]
    with pytest.raises(ValueError):
        decision(rows[1:])


def test_strict_physical_signature():
    checks=dict(bottom_flush=False,footprint_fits=False,keyed_end_correct=True,stationary=True,gripper_clear=True)
    assert strict(checks)
    for key,v in checks.items():
        assert not strict(checks|{key:not v})


def test_nearest_excludes_self_and_ties():
    x=torch.tensor([[0.],[5.],[1.],[4.]])
    assert all(t["credit"]==0 for t in nearest(x,[0,0,1,1]))
    assert all(t["credit"]==.5 for t in nearest(torch.zeros_like(x),[0,0,1,1]))
    assert all(t["credit"]==1 for t in nearest(x,[0,1,0,1]))
    with pytest.raises(ValueError):
        nearest(x,[0,0,0,1])
