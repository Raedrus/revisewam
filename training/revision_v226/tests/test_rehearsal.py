import json

import pytest

from training.revision_v226.rehearsal import run_rehearsal
from training.revision_v226.transaction import ARMS, BUDGETS


def test_rehearsal_uses_exact_gate_and_one_independent_verification():
    report = json.loads(json.dumps(run_rehearsal(), allow_nan=False))
    assert report["software_only"] and not report["promoted"]
    assert report["real_fits"] == report["physical_starts"] == report["quiet_false_alarms"] == 0
    cases = report["cases"]
    for name in ("actionable", "alternate"):
        case = cases[name]
        assert case["status"] == "MOCK_COMMIT"
        select, verify = (case["panels"][key] for key in ("SELECT", "VERIFY"))
        assert select["decision"] == verify["decision"] == case["disposition"]
        assert set(select["bounds"]["arms"]) == set(ARMS) - {"KEEP"}
        assert set(verify["bounds"]["arms"]) == {select["decision"]}
        assert select["bounds"]["one_sided_error"] == pytest.approx(.05 / 30)
        assert verify["bounds"]["one_sided_error"] == pytest.approx(.05 / 6)
        assert select["assignments"] == 6 * sum(BUDGETS["SELECT"])
        assert verify["assignments"] == 2 * sum(BUDGETS["VERIFY"])
        for panel in (select, verify):
            bounds = panel["bounds"]["arms"][case["disposition"]]
            assert bounds["gain_lower"] > 0 and bounds["loss_upper"] <= .05
            assert bounds["new"]["coverage"] >= .9 and bounds["protected"]["coverage"] >= .9
    for name in ("missing", "zero", "stale", "unobservable", "clean"):
        assert not cases[name]["panels"] and cases[name]["disposition"] == "KEEP"
    assert set(cases["no_gain"]["panels"]) == {"SELECT"}
    for name in ("coverage", "lost_wins"):
        panels = cases[name]["panels"]
        chosen = panels["SELECT"]["decision"]
        failed = panels["VERIFY"]["bounds"]["arms"][chosen]
        assert panels["VERIFY"]["decision"] == "KEEP" and not failed["eligible"]
        if name == "lost_wins":
            assert failed["loss_upper"] > .05 and failed["protected"]["losses"] > 0
        else:
            assert failed["new"]["coverage"] < .9 and failed["new"]["adverse"] > 0
    for name in ("interrupted", "corrupt"):
        assert cases[name]["total"] == cases["actionable"]["total"]
        assert cases[name]["status"] == "ROLLED_BACK"
        assert cases[name]["active"] == cases[name]["parent"]
    late = report["late_disturbance"]
    assert late["distinct_prediction_locks"] == 1 and late["distinct_observed_losses"] == 2
    monitor = report["monitor"]
    assert set(monitor["mixed"]["crossing"]) == {"forecast", "execution", "seating"}
    assert monitor["persistent"]["assigned"] == 6
    assert monitor["skip_then_persistent"]["assigned"] == 7
    assert monitor["long_gap"]["assigned"] == 18
    assert monitor["delayed"]["delay_including_onset"] > 0
