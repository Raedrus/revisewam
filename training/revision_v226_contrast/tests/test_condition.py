"""No sensor archive, grades, or actor training required."""

from itertools import product
from copy import deepcopy
import pytest
import numpy as np
from training.revision_v22.contracts import load, serial
from training.revision_v226_contrast import registration as reg, contrast as s, observe, analysis
from training.revision_v226_redesign import metrics


def fake():
    cfg = load(reg.PLAN)
    rows = load(reg.REG)["rows"]
    obs = []
    for r in rows:
        k = cfg["panel_mm"].index(r["goal"])
        high = r["mode"] == "flat2"
        obs.append(
            dict(
                slot=r["slot"],
                index=k,
                xyz=[0.0, 0.0, 0.002 * int(high)],
                axis=[1.0, 0.0, 0.0],
                initial_joints=[0.0] * 9,
                exact=True,
                accepted=True,
                available=True,
                lift=True,
                opening=True,
                sustained=True,
                status="fake",
                rgb="u",
                clear=k == (3 if high else 2),
                hand={
                    "codes": [[0.0] * 4] * 4,
                    "optical": dict(
                        centre_mm=[0.0, 0.0, 2.0 * int(high)], sensitivity_mm=[0.0, 0.0, 0.25]
                    ),
                },
            )
        )
    return rows, obs, cfg


def test_design_and_exclusion():
    rows, obs, cfg = fake()
    assert rows == reg.assign(cfg)
    assert len(set(k["group"] for k in rows)) == 2
    assert all((r["arm"], r["role"], r["gap"]) == ("P1", "intervention_test", None) for r in rows)
    overlap = {tuple(r["jitter"]) for r in load(reg.old.REG)["rows"]} & {
        tuple(r["jitter"]) for r in rows
    }
    assert not overlap
    assert [r["layout"] for r in rows[::28]] == ["IO", "OI", "OI", "IO"]
    s.validate(rows, obs, cfg)


def test_full_reversal_is_still_a_simple_preparation_table():
    rows, obs, cfg = fake()
    z = s.report(rows, obs, cfg)
    assert z["full"]["hindsight"] == 8 and not z["eligible"]
    assert len(z["full"]["directions"]) == 84
    assert len(z["full"]["reversals"]) == 2
    assert z["full"]["tables"]["rack"]["gap"] == 0.5 and z["full"]["tables"]["both"]["gap"] == 0.0
    assert len(z["historical"]["directions"]) == 24 and z["historical"]["hindsight"] == 4
    assert not z["historical"]["reversals"]
    assert all(len(p["sensitivity"]) == 2 for p in z["full"]["reversals"])
    serial(z)


def test_no_credit_for_a_missing_or_misplaced_member():
    rows, obs, cfg = fake()
    with pytest.raises(ValueError):
        s.report(rows[:-1], obs[:-1], cfg)
    with pytest.raises(ValueError):
        s.report([rows[0]] + rows[:-1], obs, cfg)
    with pytest.raises(ValueError):
        s.report(rows, obs[::-1], cfg)
    i = next(i for i, o in enumerate(obs) if o["clear"])
    obs[i]["clear"] = None
    z = s.report(rows, obs, cfg)["full"]
    assert len(z["reversals"]) == 1 and z["hindsight"] == 7
    assert z["tables"]["both"]["potential"] == 8
    obs[i]["clear"] = False
    z = s.report(rows, obs, cfg)["full"]
    assert z["repeat_counts"]["split"] == 1 and z["tables"]["both"]["potential"] == 7
    assert len(z["reversals"]) == 1


def test_no_credit_from_unmatched_unknown_or_incomplete():
    rows, obs, cfg = fake()
    obs[1]["xyz"][0] = 0.0021
    z = s.report(rows, obs, cfg)
    assert sum(a["eligible"] for a in z["alignment"]) == 3
    assert z["full"]["hindsight"] == 6 and len(z["full"]["reversals"]) == 1
    assert z["full"]["tables"]["both"]["potential"] == 8
    obs[1]["xyz"][0] = 0.0
    obs[1]["initial_joints"][0] = 0.00011
    assert not s.align(rows, obs, cfg)[0]["eligible"]
    obs[1]["exact"] = False
    assert not s.align(rows, obs, cfg)[0]["eligible"]


def test_hold_needs_both_parents_and_same_direction():
    rows, obs, cfg = fake()
    for r, t in zip(rows, obs):
        if r["ordinal"] == 1:
            t["hand"]["optical"]["centre_mm"][2] *= -1
    z = s.report(rows, obs, cfg)
    assert len(z["full"]["reversals"]) == 2
    assert not any(p["holds"] for p in z["full"]["reversals"])
    for o in obs:
        o["hand"]["optical"] = None
    assert all(t["observed"] is None for t in s.report(rows, obs, cfg)["full"]["distances"])


def test_no_fake_success_or_proxy():
    rows, obs, cfg = fake()
    for o in obs:
        o.update(clear=False, rgb="s", status="abort_withdrawal")
    z = s.report(rows, obs, cfg)
    assert z["full"]["all_failed"] == 8 and z["full"]["hindsight"] == 0
    assert not z["full"]["reversals"]
    assert observe.consequence("interrupted", True, True) is None
    assert observe.consequence("sensor_fault", None, None) is None
    assert observe.consequence("withdrawn", True, None) is None
    assert observe.consequence("withdrawn", True, True) is True
    assert observe.consequence("abort_withdrawal", True, None) is False


def test_held_prediction_uses_factual_command_and_averages_seeds_first():
    rows, obs, cfg = fake()
    n = len(rows)
    x = np.zeros((n, 2, 7, 4, 3, 18, 4))
    choices = []
    ranks = []
    for i, (r, t) in enumerate(zip(rows, obs)):
        x[i, :, t["index"], :, 0] += 1
        x[i, :, t["index"], :, 1] -= 1
        choices.append(dict(slot=r["slot"], position=i, goals=list(range(7)), usable=True))
        t["goal"] = t["index"]
        ranks.append(
            dict(
                slot=r["slot"],
                scores=np.zeros((2, 7, 18)).tolist(),
                choices=[[0] * 18] * 2,
                usable=True,
            )
        )
    ans = analysis.accuracy(rows, obs, choices, x, ranks, s.align(rows, obs, cfg))
    assert ans["primary"]["total"]["n"] == 112 and ans["change"]["total"]["n"] == 56
    assert ans["change"]["total"]["arms"]["balanced"]["diff_Z"] == 0
    serial(ans)
    ranks[1]["choices"][1][0] = 1
    with pytest.raises(ValueError):
        analysis.accuracy(rows, obs, choices, x, ranks, s.align(rows, obs, cfg))


def test_intervention_role_never_admits_fitting():
    from training.revision_v22.registry import USES

    assert reg.ROLE in USES["screen"]
    assert all(reg.ROLE not in v for k, v in USES.items() if k != "screen")
