"""The portable evidence check recomputes outcomes without opening any motion data."""

from copy import deepcopy

import pytest
from handoff.check_v226_refinement import REPORT, read, parent, signed, audit_changes
from training.revision_v226_refinement import inspection


def test_render_and_recompute_without_torch():
    assert inspection.render() == inspection.HTML.read_bytes()
    assert inspection.render().count(b"<article>") == 42


@pytest.mark.parametrize("corruption", ["source", "outcome", "gain"])
def test_refuse_false_decision_credit(corruption):
    metrics = read(REPORT / "metrics.json")["heads"]["bilinear"]
    route = signed(parent.REPORT / "observed-events.json")["route"]
    controls = {"old_combined": metrics["baselines"]["old_combined"]}
    target = deepcopy(metrics["forecasts"]["combined"]["scene"])
    audit_changes(target, controls, route)
    c = target["versus"]["old_combined"]
    if corruption == "source":
        c["changed_rows"][0]["current_match"] += 1
    elif corruption == "outcome":
        c["changed_rows"][1]["proxy_difference"] = -1
    else:
        c["identified_gain_interval"] = [4, 4]
    with pytest.raises(ValueError, match="Unsupported benefit"):
        audit_changes(target, controls, route)
