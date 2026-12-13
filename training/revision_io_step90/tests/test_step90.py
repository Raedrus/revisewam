from itertools import combinations
from math import comb

import numpy as np
import pytest
from training.revision_io_step90.endpoints import decide, rank_test, signal, STEP, LIMIT, HZ, N
from training.revision_io_step90.study import Step90, observe_place, PREV, read
from training import rack_skills


def test_population():
    m = Step90().schedule()
    previous = read(PREV / "manifest.json")
    old = {tuple(j["reset_jitter"]) for j in previous["scenes"]}
    assert m["count"] == 72 and len(m["scenes"]) == N == 24
    assert m["capture"]["control_hz"] == HZ == 30 and STEP / HZ == 3
    assert m["split"] == "development" and m["randomization_seed"] == 477401
    for j in m["scenes"]:
        assert tuple(j["reset_jitter"]) not in old
        assert sorted(j["order"]) == [-12, 12, 32]
        assert j["side"] == "right" and j["layout"] == "IO" and j["stop_gap_mm"] == .8
        assert j["guide_mm"] == [24, 35] and j["lip_mm"] == 32


@pytest.mark.parametrize("length", [89, 90, 180])
def test_passive_after_ninetieth_command_before_next(monkeypatch, length):
    steps, records = [], []
    q = np.zeros(9)
    def sense():
        return None, None, q
    def step(c):
        steps.append(c)
        q[0] = len(steps)*.001
    def place(s, advance, *args):
        for c in range(length):
            advance(c)
        return "unchanged"
    monkeypatch.setattr(rack_skills, "tip_pose", lambda q:(q[:3], None, None))
    wrapped = observe_place(place, lambda r:records.append((len(steps), r)))
    assert wrapped(sense, step, np.zeros(2), [5, 0], 89) == "unchanged"
    assert steps == list(range(length))
    if length < STEP:
        assert not records
    else:
        assert len(records) == 1
        time, reading = records[0]
        assert time == reading["step"] == 90 and reading["xy_mm"] == pytest.approx(1.)
        assert reading["warning"]


def test_threshold_and_target(monkeypatch):
    monkeypatch.setattr(rack_skills, "tip_pose", lambda q:(q[:3], None, None))
    assert LIMIT == .35
    for x in (.349, .35, .351):
        reading = signal(np.array([x/1000, .1, 42]), [0, .08], [0, 2], 20.)
        assert reading["warning"] == (x >= .35)
    with pytest.raises(ValueError):
        signal(np.full(9, np.nan), [0, 0], [1, 0], 0.)


@pytest.mark.parametrize("x", [[2,2,1,1,3,5,4], [1]*7, list(range(7)), list(range(7))[::-1]])
def test_ties_and_direction_against_enumeration(x):
    def score(ids):
        return sum((x[i] > x[j]) + .5*(x[i] == x[j])
                   for i in ids for j in range(7) if j not in ids)
    obs = [0, 4, 5]
    ranks = rank_test(x, [i in obs for i in range(7)])
    assert ranks["auc"] == score(obs) / 12
    assert ranks["assignments"] == comb(7, 3)
    assert ranks["tail"] == sum(score(ids) >= score(obs) for ids in combinations(range(7), 3))


def examples():
    return [dict(reset=i, grade="seated" if i<12 else "failed", available=True, released=True,
                 decision=113+i, xy_mm=.2 if i<12 else .6, warning=i>=12) for i in range(N)]


def test_replication_and_nonreplication():
    rows = examples()
    stats = decide(rows)
    assert stats["result"] == "replicated" and stats["perfect"] and stats["p"] == 1/comb(24, 12)
    assert stats["tp"] == stats["tn"] == 12 and stats["min_lead_commands"] == 23
    rows[0].update(xy_mm=.65, warning=True)
    stats = decide(rows)
    assert stats["result"] == "replicated" and not stats["perfect"] and stats["fp"] == 1
    for row in rows:
        row.update(xy_mm=.1, warning=False)
    assert decide(rows)["result"] == "did not replicate"


def test_incomplete_and_withheld():
    rows = examples()
    with pytest.raises(ValueError):
        decide(rows[:-1])
    rows[0].update(grade="partial_seat")
    rows[1].update(released=False)
    rows[2].update(available=False, xy_mm=None, warning=None)
    stats = decide(rows)
    assert stats["eligible"] == 22 and stats["misses"] == 13 and stats["fn"] == 1
    for row in rows[12:]:
        row.update(released=False)
    assert decide(rows)["result"] == "inconclusive"
    for row in rows:
        row.update(available=False)
    assert decide(rows)["auc"] is None and decide(rows)["result"] == "inconclusive"
