"""Synthetic contract tests, with no physical interpretation."""
from dataclasses import fields
import numpy as np
import pytest
from .model import ProgressModel,Reading
from .controller import ShadowController
from training.revision_v2.contracts import PickupV2


def reading(level,gap=.02):
    q=np.zeros((5,9),np.float32)
    q[:,7:]=gap/2
    return Reading(np.full((4,128,128,3),level,np.uint8),q)


def example(reverse=False):
    start,place,good,bad=reading(0),reading(40),reading(160,.08),reading(200,.02)
    a,b=(bad,good) if reverse else (good,bad)
    transitions=[(start,"grasp",a),(start,"carry",b),(place,"place",good),
                 (good,"stop",good),(bad,"stop",bad)]
    return ProgressModel(transitions,[(x,y) for x,y,_ in transitions],k=1)


def test_same_observation_different_effects():
    x=reading(0)
    a,b=example(),example(True)
    assert a.decide(x).supported==(True,True,False,False)
    assert a.decide(x).option=="grasp"
    assert b.decide(x).option=="carry"
    assert a.direct(x)==b.direct(x)


def test_queries_have_no_stage_and_no_sequence_pointer():
    assert [f.name for f in fields(Reading)]==["rgb","q"]
    model=example()
    for _ in range(2):
        assert model.decide(reading(40)).option=="place"
        assert model.decide(reading(160,.08)).option=="stop"
        assert model.decide(reading(0)).option=="grasp"
        assert model.decide(reading(255)).option=="abstain"
    with pytest.raises(TypeError):
        model.decide(dict(stage=2))


def test_invalid_measurements():
    with pytest.raises(ValueError):
        Reading(reading(0).rgb,np.full((5,9),np.nan,dtype=np.float32))
    with pytest.raises(ValueError):
        Reading(reading(0).rgb[1:],reading(0).q)


def test_no_motion_on_unknown_or_stop():
    from types import SimpleNamespace
    model=ShadowController(example(),[SimpleNamespace(skill=j) for j in range(3)],None)
    for level,gap,decision in ((160,.08,"stop"),(255,.02,"abstain")):
        frame=np.full((960,1280,3),level,np.uint8)
        r=reading(level,gap)
        choice,value=model.propose(frame,frame,r.q,r.q[-1],PickupV2(12,13))
        assert choice.option==decision and value is None

