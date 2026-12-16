from dataclasses import replace
import json

import pytest

from training.revision_v226.opportunity import D1, D2, screen, synthetic_panel, synthetic_report


def run(panel, replication=None):
    return screen(*panel, hold_minimum=.5, replication=replication)


def test_synthetic_defects_and_full_menu_height_only_survival():
    report = synthetic_report()
    json.dumps(report, allow_nan=False)
    cases = report["cases"]
    for name, case in cases.items():
        d = case["D1"]
        assert d["attempts"]["n"] == 224 and len(d["menus"]) == 16
        assert len(d["pairs"]) == 42 and sum(p["covered_by_D2"] for p in d["pairs"]) == 12
        assert case["dependent_historical_view"]["attempts"]["n"] == 128
        if name != "matched":
            assert not case["D1_gate"] and not case["scene_sensitive"] and case["D2"] is None
    assert cases["constant"]["D1"]["tables"]["constant"] == 1.
    assert cases["fixture"]["D1"]["gaps"]["rack"] == 0.
    lookup = cases["four_cell"]["D1"]
    assert lookup["reversals"] and lookup["gaps"]["rack"] > .15
    assert lookup["gaps"]["rack_preparation"] == 0.
    disjoint = cases["disjoint"]["D1"]
    assert not disjoint["reversals"] and disjoint["all_failed"] == 8
    height = cases["height_only"]
    assert height["dependent_historical_view"]["all_failed"] == 16
    assert height["D1"]["envelope"] == 1. and len(height["D1"]["covered"]) == 2
    assert all(r["free"][1] == r["flat2"][1] == 17 for r in height["D1"]["covered"])


def test_matched_replication_predeclared_menu_both_panels_required():
    first = synthetic_panel("D1", "matched")
    pending = run(first)
    assert pending["D1_gate"] and not pending["scene_sensitive"]
    r = run(first, synthetic_panel("D2", "matched"))
    assert r["scene_sensitive"] and r["D2"]["attempts"]["n"] == 128
    assert r["replicated"] == [{"free": [12, 13], "flat2": [12, 17], "rack": "IO"}]
    assert len(r["D2"]["pairs"]) == 12
    assert not r["autonomous_credit"] and not r["seven_intent_controller_qualified"]


@pytest.mark.parametrize("change", [
    {"pair": (D2[2], D2[1])}, {"pair": (D2[0], D2[2])}, {"rack": "OI"},
])
def test_other_direction_pair_or_rack_cannot_replicate(change):
    r = run(synthetic_panel("D1", "matched"), synthetic_panel("D2", "matched", **change))
    assert r["D1"]["passes"] and r["D2"]["passes"]
    assert not r["replicated"] and not r["scene_sensitive"]


def test_outside_fixed_subset_is_a_coverage_limit_and_cannot_open_d2():
    panel = synthetic_panel("D1", "matched", pair=(D1[0], D1[4]))
    d = run(panel)
    assert d["D1"]["passes"] and d["D2_coverage_limitation"] and not d["D1_gate"]
    with pytest.raises(ValueError, match="did not qualify"):
        run(panel, synthetic_panel("D2", "matched"))


@pytest.mark.parametrize("change", [{"outcome": None}, {"matched": False}, {"supported": False}])
def test_unreliable_losses_do_not_lower_rival_or_manufacture_reversal(change):
    roster, rows = synthetic_panel("D1", "matched")
    for i, t in enumerate(rows):
        if t.assignment.action == D2[0] and t.outcome is False:
            rows[i] = replace(t, **change)
    result = run((roster, rows))
    assert result["D1"]["tables"]["constant"] == 1. and not result["D1_gate"]
    # One reliable failure is enough to rule out two wins, but not a loss pair.
    index = next(i for i, x in enumerate(roster) if x.action == D2[0] and x.rack == "IO"
                 and x.parent.endswith("-0") and x.preparation == "free")
    rows[index] = replace(rows[index], outcome=False, matched=True, supported=True)
    menu = run((roster, rows))["D1"]["menus"][0]
    assert not menu["actions"][1]["potential"] and not menu["actions"][1]["loss"]


@pytest.mark.parametrize("field", ["outcome", "supported", "matched", "hold"])
def test_shared_parent_and_reproducible_hold_required(field):
    roster, rows = synthetic_panel("D1", "matched")
    for i, x in enumerate(roster):
        if x.parent.endswith("-0") and x.preparation == "free" and x.repeat == 1:
            rows[i] = replace(rows[i], **{field: None if field in ("outcome", "hold") else False})
    assert not run((roster, rows))["D1_gate"]


@pytest.mark.parametrize("panel", ["D1", "D2"])
def test_no_missing_duplicate_or_reassigned_starts(panel):
    roster, rows = synthetic_panel(panel, "matched")
    def assess(data):
        return run(data) if panel == "D1" else run(synthetic_panel("D1", "matched"), data)
    for bad in ((roster, rows[1:]), (roster, [rows[1], *rows[1:]]),
                (roster[1:], rows[1:]), (roster[::-1], [replace(rows[0],
                 assignment=replace(roster[0], slot="changed")), *rows[1:]])):
        with pytest.raises(ValueError, match="attempt"):
            assess(bad)
    assert assess((roster, rows[::-1]))["D1_gate"]


@pytest.mark.parametrize("field", ["slot", "parent"])
def test_disjoint_replication_ids(field):
    roster, rows = synthetic_panel("D2", "matched")
    roster = [replace(x, **{field: getattr(x, field).replace("D2", "D1")}) for x in roster]
    rows = [replace(t, assignment=x) for x, t in zip(roster, rows, strict=True)]
    with pytest.raises(ValueError, match="reused"):
        run(synthetic_panel("D1", "matched"), (roster, rows))


def test_same_reversal_cannot_rescue_a_table_in_d2():
    roster, rows = synthetic_panel("D2", "matched")
    for i, x in enumerate(roster):
        if x.rack == "IO":
            action = D2[1] if x.preparation == "free" else D2[2]
            rows[i] = replace(rows[i], outcome=x.action == action)
    case = run(synthetic_panel("D1", "matched"), (roster, rows))
    assert case["replicated"] and case["D2"]["gaps"]["rack_preparation"] == 0.
    assert not case["scene_sensitive"]


def test_full_reversal_with_inconsistent_hold_direction_is_inconclusive():
    roster, rows = synthetic_panel("D1", "matched")
    rows = [replace(t, hold=1.-t.hold) if t.assignment.parent.endswith("-0") else t for t in rows]
    case = run((roster, rows))
    assert case["D1"]["gaps"]["rack"] > .15 and not case["D1_gate"]


@pytest.mark.parametrize("law", ["fixture", "four_cell", "disjoint", "height_only"])
def test_old_screen_false_positives_cannot_open_new_gate(law):
    from hashlib import sha256
    from training.revision_v22 import opportunity as prior

    def key(s):
        return sha256(s.encode()).hexdigest()

    roster, rows = synthetic_panel("D1", law)
    legacy = []
    for x, t in zip(roster, rows, strict=True):
        setup = x.rack + "-" + x.preparation
        legacy.append(prior.Trial(key(x.slot), key(x.parent), setup, key(x.parent + setup),
                                  x.repeat, x.action, t.outcome, False, t.supported, t.matched))
    assert prior.screen([r.slot for r in legacy], legacy, prior.SEVEN)["has_opportunity"]
    assert not run((roster, rows))["D1_gate"]
