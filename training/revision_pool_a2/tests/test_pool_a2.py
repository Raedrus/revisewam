from collections import Counter
import numpy as np
import pytest
from training.revision_pool_a2.protocol import schedule,GAPS,MODES
from training.revision_pool_a2.collect import geometry
from training.revision_pool_a2.results import cell,contrast,physical,summarize_gain
from training.revision_pool_a_audit.neighbors import operators,squared


def test_allocation():
    m=schedule()
    assert m==schedule() and len({tuple(b["jitter"]) for b in m["blocks"]})==4
    assert len({j["trial"] for b in m["blocks"] for j in b["trials"]})==96
    for b in m["blocks"]:
        assert len(b["starts"])==8
        assert Counter(j["scene"] for j in b["trials"])=={x["scene"]:3 for x in b["starts"]}
        for rep in range(3):
            assert {(j["mode"],j["gap"]) for j in b["trials"] if j["rep"]==rep}=={
                (v,g) for v in MODES for g in GAPS}


def test_matched_static_setup():
    for b in schedule()["blocks"]:
        for gap in GAPS:
            a,c,r,s=[geometry(b["jitter"],dict(mode=v,gap=gap)) for v in ("center","color","raised","offset")]
            assert a|dict(color=True)==c
            assert np.isclose(r["tab"][2]-a["tab"][2],.003)
            assert a["stop"]==r["stop"]
            axis=np.array([np.cos(a["yaw"]),np.sin(a["yaw"])])
            diff=np.subtract(s["stop"],a["stop"])[:2]
            assert np.isclose(diff@axis,0) and np.isclose(np.linalg.norm(diff),.024)
            assert np.isclose((np.subtract(a["tab"],a["stop"])[:2]@axis)*1000,55+gap)


def make(p):
    return dict(block=1,gap=4,usable=1,pitch_deg=p,pitch_deg_min=p-.04,pitch_deg_max=p+.04,
                pitch_deg_range=.08,lift_pitch_deg=p,strict_pitch_deg=p,longitudinal_mm=0)


def test_physical_specificity():
    def check(**changes):
        return contrast("raised",make(0),make(1)|changes,make(.04))["passes"]
    assert check()
    assert not check(lift_pitch_deg=-1)
    assert not check(usable=0)
    assert not check(strict_pitch_deg=.1)
    assert not check(longitudinal_mm=-2.1)
    assert not check(pitch_deg_min=0)
    assert not contrast("raised",make(0),make(1),make(.55))["passes"]


def test_both_gaps_and_nuisance():
    rows=[dict(gap=g,direction=1,block=i,nuisance_ok=True) for g in GAPS for i in range(4)]
    assert physical(rows)["passed"]
    rows[0]["direction"]=0
    assert physical(rows)["passed"]
    rows[1]["direction"]=0
    assert not physical(rows)["passed"]
    for r in rows[:4]:
        r["direction"]=-1
    assert not physical(rows)["passed"]
    for r in rows[:4]:
        r.update(direction=1,nuisance_ok=False)
    assert not physical(rows)["passed"]


def test_forecast_requires_every_start_and_at_least_three_blocks():
    b=np.repeat(np.arange(1,5),4)
    ref=np.ones(16)
    pred=np.full(16,.5)
    assert summarize_gain(ref,pred,b,b>0)["passed"]
    assert not summarize_gain(ref,pred,b,b>1)["passed"]
    pred[:8]=1
    assert not summarize_gain(ref,pred,b,b>0)["passed"]


def test_detection_of_reused_repeats():
    with pytest.raises(ValueError):
        cell([dict(rep=0)]*3)


def test_block_exclusion_for_retrieval():
    blocks=np.repeat(np.arange(4),8)
    gaps=np.tile(np.repeat([4,16],4),4)
    bank={k:squared(np.arange(32)) for k in ("start","rgb","code0","code1","code2")}
    ops,supported=operators(bank,np.ones(32,bool),blocks,gaps,np.ones(32,bool))
    assert supported.all()
    for op in ops.values():
        w=op-np.eye(32)
        assert not w[blocks[:,None]==blocks].any()
        assert not w[gaps[:,None]!=gaps].any()
