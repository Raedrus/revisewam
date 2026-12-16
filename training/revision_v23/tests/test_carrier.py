"""Software tests use no simulation outcomes, model choices or live evaluation records."""

from collections import Counter
import numpy as np
import pytest
from sim.revisewam_v23 import carrier
from training.revision_v22.contracts import load, serial
from training.revision_v22.registry import USES
from training.revision_v23 import contrast as c, registration as reg, observe, analysis


def sample():
    rows = load(reg.REG)["rows"]
    cfg = load(reg.PLAN)
    items = []
    for r in rows:
        g = cfg["panel_mm"].index(r["goal"])
        delta = 0.0 if r["mode"] == "open" else 4.0
        items.append(
            dict(
                slot=r["slot"],
                index=g,
                exact=True,
                accepted=True,
                available=True,
                hand=dict(
                    codes=[[0.0] * 4] * 4,
                    optical=dict(centre_mm=[delta, 0.0, 0.0], sensitivity_mm=[0.5, 0.2, 0.1]),
                ),
                xyz=[0.45, -0.11, 0.006],
                axis=[1.0, 0.0],
                initial_joints=[0.0] * 9,
                opening=True,
                lift=True,
                sustained=True,
                clear=g == (1 if r["mode"] == "open" else 2),
                status="synthetic",
                rgb="u",
            )
        )
    return rows, items, cfg


def test_solid_dimensions_and_bare_tab_clearance():
    check = carrier.design_checks()
    assert check["west"]["opening_mm"] == [-28.0, 4.0]
    assert check["east"]["opening_mm"] == [-4.0, 28.0]
    for rack, t in check.items():
        assert t["outside_tab_mm"] == 8 and t["outside_clear_seat_mm"] == 6
        for size, mid in carrier.modules(rack).values():
            assert mid[2] - size[2] / 2 == 7
            assert abs(mid[0]) + size[0] / 2 <= 71
            assert mid[1] + size[1] / 2 < -19


def test_source_independent_of_goal_and_station():
    class Stub:
        def prepare(self, data):
            return data

    for mode, gap in carrier.FEEDS.items():
        for layout in carrier.TRACKS:
            for goal in load(reg.PLAN)["panel_mm"]:
                row = dict(layout=layout, mode=mode, gap=gap, jitter=[0.0] * 3, goal=goal)
                assert carrier.prepare(Stub(), row) == dict(mode="free", gap=gap, jitter=[0.0] * 3)
                row["gap"] = 5
                with pytest.raises(ValueError):
                    carrier.prepare(Stub(), row)


def test_full_roster_ledger_and_frozen_values():
    rows, obs, cfg = sample()
    assert reg.assign(reg.config()) == rows
    assert Counter(r["batch"] for r in rows) == {i: 42 for i in range(4)}
    assert set(c.cellkey(r) for r in rows) == set(
        c.product((0, 1), carrier.TRACKS, carrier.FEEDS, map(tuple, cfg["panel_mm"]), (0, 1))
    )
    assert all(r["arm"] == "P1" and r["role"] == "intervention_test" for r in rows)
    assert [k for k, roles in USES.items() if reg.ROLE in roles] == ["screen"]
    assert not any(cfg["forbidden"].values())
    assert len({tuple(r["jitter"]) for r in rows}) == 2
    for origin in (reg.old.REG, reg.old.old.REG, reg.old.old.old.REG):
        assert not {tuple(r["jitter"]) for r in rows} & {
            tuple(r["jitter"]) for r in load(origin)["rows"]
        }


def test_transfer_cannot_be_an_implicit_table():
    rows, obs, cfg = sample()
    d = c.report(rows, obs, cfg)
    assert d["full"]["n"] == 12 and d["full"]["hindsight"] == 12
    for name, n in (("full", 84), ("historical", 24)):
        t = d[name]
        assert sum(len(v["directions"]) for v in t["contrasts"].values()) == 3 * n
        assert t["tables"]["rack"]["known"] == 8
        assert t["tables"]["both"]["known"] == 12
        assert t["tables"]["presence"]["known"] == 12
        assert len(t["contrasts"]["open_g16"]["witnessed"]) == 2
    assert d["gates"]["primary_hold_reversal"] and not d["gates"]["beyond_table"]
    assert not any(
        d[k]
        for k in (
            "eligible",
            "formal",
            "promotion",
            "autonomous",
            "sensor_requirements_met",
            "seat",
        )
    )
    serial(d)


def test_sensitive_reversal_on_full_panel_cannot_promote():
    rows, obs, cfg = sample()
    for row, o in zip(rows, obs):
        if row["mode"] == "g4":
            o["clear"] = o["index"] == 5 + row["ordinal"]
    d = c.report(rows, obs, cfg)
    assert d["full"]["hindsight"] == 12 and d["full"]["tables"]["both"]["known"] == 10
    assert d["sensor_requirements_met"] and not d["eligible"] and not d["promotion"]


@pytest.mark.parametrize("fault", ["lift", "unknown", "split", "optical", "sign", "sensitivity"])
def test_no_spurious_primary_witness(fault):
    rows, obs, cfg = sample()
    for r, o in zip(rows, obs):
        if r["ordinal"] != 0 or r["mode"] != "g16":
            continue
        if fault == "lift" and o["index"] == 1:
            o["accepted"] = o["available"] = False
        if fault == "unknown" and o["index"] == 2:
            o["clear"] = None
        if fault == "split" and o["index"] == 2 and not r["repeat"]:
            o["clear"] = False
        if fault == "optical":
            o["hand"]["optical"] = None
        if fault == "sign":
            o["hand"]["optical"]["centre_mm"][0] = -4
        if fault == "sensitivity":
            o["hand"]["optical"]["sensitivity_mm"][0] = 3.0
    q = c.report(rows, obs, cfg)
    assert not q["gates"]["primary_hold_reversal"]
    if fault == "unknown":
        assert q["full"]["tables"]["both"]["potential"] == 12


def test_unmatched_unknown_or_missing_cannot_help():
    rows, obs, cfg = sample()
    for wrong in (rows[:-1], rows[:-1] + rows[:1], rows[::-1]):
        with pytest.raises(ValueError):
            c.report(wrong, obs, cfg)
    assert all(t["pairs"] == 861 for t in c.align(rows, obs, cfg))
    obs[4]["xyz"][0] += 0.0021
    q = c.report(rows, obs, cfg)
    assert not q["alignment"][0]["eligible"]
    assert q["full"]["hindsight"] == 9 and not q["gates"]["matched"]
    assert q["full"]["tables"]["both"]["potential"] == 12
    for o in obs:
        o.update(clear=False, rgb="s")
    q = c.report(rows, obs, cfg)
    assert q["full"]["hindsight"] == 0 and q["full"]["all_failed"] == 9


def test_sensor_failure_and_settlement():
    assert observe.consequence("withdrawn", True, True) is True
    assert observe.consequence("withdrawn", False, None) is False
    assert observe.consequence("abort_withdrawal", True, None) is False
    assert observe.consequence("withdrawn", True, None) is None
    assert observe.consequence("sensor_fault", None, None) is None


def test_factual_alignment_and_predecision_masks():
    rows, obs, cfg = sample()
    n = len(rows)
    grips = np.zeros((n, 2, 7, 4, 3, 18, 4))
    choices = []
    scores = []
    for i, r in enumerate(rows):
        idx = obs[i]["index"]
        obs[i]["goal"] = idx
        grips[i, :, idx, :, 0] += 1.0
        grips[i, :, idx, :, 1] -= 1.0
        choices.append(dict(slot=r["slot"], usable=True, position=i, goals=list(range(7))))
        scores.append(
            dict(
                slot=r["slot"],
                usable=True,
                scores=np.zeros((2, 7, 18)).tolist(),
                choices=[[0] * 18, [0] * 18],
            )
        )
    d = analysis.accuracy(rows, obs, choices, grips, scores, c.align(rows, obs, cfg))
    assert d["primary"]["total"]["n"] == 168
    assert all(len(v["matched_ids"]) == 56 for v in d["changes"].values())
    assert all(
        v["change"]["total"]["arms"]["balanced"]["diff_Z"] == 0 for v in d["changes"].values()
    )
    serial(d)
    scores[0]["choices"][1][0] = 1
    with pytest.raises(ValueError):
        analysis.accuracy(rows, obs, choices, grips, scores, c.align(rows, obs, cfg))
