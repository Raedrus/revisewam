"""No grade, future action, motion or pretrained bundle needed."""
from dataclasses import replace

import numpy as np
import pytest

from training.revision_v2.contracts import digest, serial
from training.revision_v226.route_effects import Competition, compare, from_forecasts
from training.revision_v226.route_probe import MODEL, _decisions, _pair, _summary


def packet():
    return Competition(branch=(((0., .1, .9), (0., .9, .1)),)*3,
                       leaf=((.9, .1),)*3, payoff=((.1, .7),)*3,
                       preference=((.37, .45),)*3)


def test_shared_factors_are_matched_per_member():
    result = compare(packet())
    assert result["scores"]["full"] == pytest.approx([.37*.82, .45*.64])
    assert result["scores"]["shared_leaf"] == pytest.approx([.37*.46, .45*.68])
    assert result["scores"]["shared_branch"] == pytest.approx([.37*.5, .45*.4])
    assert result["choices"]["full"] == "CARRY"
    assert result["choices"]["shared_both"] == "PLACE"
    assert result["choices"]["preference_only"] == "PLACE"
    assert result["choices"]["switch_when_available"] == "PLACE"
    assert result["choices"]["continue_until_finish"] == "CARRY"
    assert compare(replace(packet(), preference=((0., 0.),)*3))["choices"]["full"] == "ABSTAIN"


def test_reject_noncausal_or_incomplete_inputs():
    for invalid in ({"grades": True}, replace(packet(), leaf=((.1, .2),)),
                    replace(packet(), branch=(((.7, .7, .1), (0., 0., 1.)),)*3),
                    replace(packet(), payoff=((np.nan, 0.),)*3)):
        with pytest.raises(ValueError):
            compare(invalid)
    with pytest.raises(ValueError):
        from_forecasts([.5], [], [])


def test_no_read_ahead_on_decision():
    d = dict(tick=0, model=MODEL, skill="GRASP")

    def stream():
        yield serial(dict(seq=0, prev=MODEL, tick=0, kind="decision", data=d)) + b"\n"
        raise AssertionError("future receipt consumed")

    current, prev, event, hist, applied = next(_decisions(stream()))
    assert current == d and prev is event is applied is None and hist == ()


def test_comparison_checks_locked_choice_and_counts_distinct_attempts():
    factors = packet()
    route = [dict(branch=[None]*7 + list(factors.branch[0]),
                  preference=[0., *factors.preference[0], .18],
                  value=[None]*7 + [.82, .64],
                  continuation=[None]*7 + list(factors.leaf[0]))]*3
    d = dict(tick=123, observation=digest(b"sensor"), skill="CARRY", selected=7,
             scores=[0.]*7 + [.37*.82, .45*.64],
             details=dict(route=route, place=[dict(opening=.7, withdrawal=1.)]*3))
    carry = (.1,)*3
    first = _pair(carry, d)
    second = _pair(carry, dict(d, tick=126))
    from collections import Counter
    x = _summary([(Counter(), [first, second])])
    assert x["changed_prefixes"]["shared_leaf"] == 2
    assert x["changed_attempts"]["shared_leaf"] == 1
    with pytest.raises(ValueError):
        _pair(carry, dict(d, skill="PLACE", selected=8))
    with pytest.raises(ValueError):
        _pair(carry, dict(d, scores=[0.]*9))
