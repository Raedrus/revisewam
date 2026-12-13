from collections import Counter
import inspect
import numpy as np
import pytest
import torch
from training.revision_isolation.protocol import schedule,MODES,GAPS
from training.revision_isolation.collect import geometry
from training.revision_isolation.results import compare,finish,classify,summarize_gain,POSE,HAND
from training.revision_isolation.forecast import score
from training.revision_isolation.boundary import hand,reject
from training.revision_isolation.motor import execute
from training.revision_sliding.audit import no_files


def test_assignment():
    m=schedule()
    assert m==schedule()
    assert len({j["trial"] for b in m["blocks"] for j in b["trials"]})==m["count"]==192
    for b in m["blocks"]:
        sources={s["scene"]:s for s in b["starts"]}
        assert len(sources)==12
        assert len({(j["scene"],j["source"],j["rep"]) for j in b["trials"]})==48
        for j in b["trials"]:
            s=sources[j["source"]]
            assert s["gap"]==j["gap"] and s["mode"]==j["donor"]
            if j["source"]!=j["scene"]:
                assert {j["donor"],j["mode"]}=={"center","color"}
        assert Counter(j["source"] for j in b["trials"] if j["source"]==j["scene"])=={k:3 for k in sources}


def test_supports():
    for b in schedule()["blocks"]:
        for g in GAPS:
            geo={v:geometry(b["jitter"],dict(gap=g,mode=v)) for v in MODES}
            bare=geo["center"]
            assert bare|dict(color=True)==geo["color"]
            assert geo["raised"]["rear"]==bare["rear"]
            for v in MODES:
                a=geo[v]
                assert a["stop"]==bare["stop"]
                if v.startswith("flat"):
                    height=int(v[-1])*.001
                    for k in ("rear","support"):
                        assert np.isclose(a[k][-1]+.0015,height)
                        assert np.isclose(np.linalg.norm(np.subtract(a[k],a["tab"])[:2]),.032)
                    assert np.isclose(a["tab"][-1],.008+height)


def sample(p):
    return dict.fromkeys((*POSE,*HAND,"lift_depth_mm","strict_depth_mm"),0.)|dict(block=1,gap=4,mode="flat2",usable=True,pitch_deg=p,pitch_deg_min=p-.08,
        pitch_deg_max=p+.08,pitch_deg_range=.16,strict_pitch_deg=p,lift_pitch_deg=p,depth_mm=0,longitudinal_mm=0)


def test_crossed_controls():
    a,b="center","color"
    group={(a,a):sample(1),(a,b):sample(4),(b,a):sample(1.1),(b,b):sample(4.2)}
    ctl=finish(group)
    assert ctl["quiet"] and ctl["own"]>3 and ctl["worst"]==pytest.approx(.2)
    group[b,a]=sample(2)
    assert not finish(group)["quiet"]
    group[b,a]["usable"]=False
    assert not finish(group)["quiet"]


def test_specificity():
    def test(**kw):
        return compare(sample(0),sample(-2)|kw,dict(worst=.1,quiet=True))["passes"]
    assert test(depth_mm=.50)
    assert not test(depth_mm=-.51)
    assert not test(usable=False)
    assert not test(longitudinal_mm=2.01)
    assert not test(pitch_deg_max=.2)
    assert not test(lift_pitch_deg=1)
    assert not test(strict_pitch_deg=-.4)
    assert not compare(sample(0),sample(-3),dict(worst=.61,quiet=False))["passes"]
    assert not compare(sample(0),sample(-.8),dict(worst=.4,quiet=True))["passes"]


def test_reader_excludes_own_block_and_ties():
    cells=[dict(gap=g,mode=m,block=i,arrivals=3) for g in GAPS for m in ("raised","flat2") for i in range(4)]
    labels=np.array([c["mode"] for c in cells])
    same=np.equal.outer(labels,labels)
    mat=np.where(same,2,3)
    np.fill_diagonal(mat,0)
    assert all(x["passed"] for x in classify({"code1":mat},cells))
    assert all(x["correct"]==4 and not x["passed"] for x in classify({"code1":mat*0},cells))
    assert not any(x["passed"] for x in classify({"code1":np.where(same,3,1)},cells))


def test_full_forecast_gate():
    b=np.repeat(np.arange(4)+1,6)
    base=np.ones(len(b))
    assert summarize_gain(base,.5*base,b,b>0)["passed"]
    assert not summarize_gain(base,.5*base,b,b>1)["passed"]
    assert not summarize_gain(base,np.where(b>2,.2,1),b,b>0)["passed"]


def test_sensor_contract():
    assert tuple(inspect.signature(score).parameters)==("packet","panel","net")
    assert tuple(inspect.signature(execute).parameters)==("original","views","q0","step","sense","lift","cfg")
    with pytest.raises(ValueError):
        hand({},torch.zeros(3,128,128),np.zeros((4,9)))
    with pytest.raises(ValueError):
        reject()
    with no_files(),pytest.raises(AssertionError):
        np.load("simulator-state.npz")
