"""No native frames are read here. All changing fixtures remain in memory."""

from dataclasses import replace
import torch
import pytest
from training.revision_v226 import repair_fit as fit, discovery_probe as d, rehearsal
from training.revision_v226_integration import revision, admission, scope, station_replay
from training.revision_v226_integration.learning import sample, train


def test_post_alarm_operational_lane_and_unavailable_arm():
    with scope.isolated_rng(22601):
        parent, *_ = revision._before()
        monitor = revision.key("synthetic_alarm")
        host = rehearsal._key("allocator")
        q = d._qualification(parent.policy)
        records = revision.cohorts(parent, monitor, host, q[0].identity(), ())
        a, b, items = records["placement"]
        assert len(b.slots) == 24 and len(items) == 8 and items[-1].sample is None
        assert len(set(x.parent for x in b.slots.values())) == 21
        assert all(x.role == "repair_fit" for x in b.slots.values())
        with pytest.raises(ValueError):
            fit.fit("FIXTURE", parent, a, b, items)
        with pytest.raises(ValueError):
            fit.fit("EXTEND", parent, a, b, items[:-1], qualification=q)
        with pytest.raises(ValueError):
            fit.fit("SCORE", parent, *records["pickup"], qualification=q)
        c = fit.fit("FIXTURE", parent, a, b, items, qualification=q)
        status = admission.stage(parent, monitor, {"FIXTURE": c}, None, None)
        assert status["disposition"] == "KEEP" and "EXTEND: missing fit" in status["rejections"]
        with pytest.raises(ValueError):
            admission.training_key("SCORE", c, None, None)
        with pytest.raises(ValueError):
            admission.stage(
                parent, monitor, {"FIXTURE": c}, None, None, rebuilds={"FIXTURE": "stale"}
            )
        with torch.no_grad():
            next(c.module.fixture.parameters()).add_(1.0)
        with pytest.raises(ValueError):
            admission.stage(parent, monitor, {"FIXTURE": c}, None, None)


def test_scoped_rehearsal():
    r = revision.audit()
    assert r["active"] == r["parent"] and r["admission"]["status"] == "INSUFFICIENT"
    assert set(r["admission"]["candidates"]) == set(r["fits"]) | {"KEEP"}
    assert r["hand_export"]["modules"] == ["core", "extra"] and r["hand_export"]["test_only"]
    assert set(r["access"]) == {"scene", "restricted", "old_detail", "shuffled"}
    assert r["old_detail"]["matching_labels"] == r["old_detail"]["eligible"] == 21
    assert r["old_detail"]["same_gain"]
    assert r["integrated"]["held"] == 12 and r["integrated"]["multiple"] == 10
    assert r["integrated"]["possible"] == r["integrated"]["changed_by_refinement"] == 0
    assert "old_detail_sufficient" in r["discovery_check"]["holds"]
    assert not r["discovery_credit"] and r["selection"] == r["verification"] == "NOT RUN"
    assert r["disposition"] == "KEEP" and not r["deployment"]
    for case in r["integrated"]["cases"]:
        assert len({k["transition"] for k in case.values()}) == 1


def test_assessment_access_denials():
    for role in ("A_access", "monitor", "B_new_fit", "B_old_valid", "SELECT", "VERIFY", "confirm"):
        with pytest.raises(ValueError):
            station_replay.index(role)
    for name in (
        "outcome.json",
        "command.json",
        "settled-workspace.png",
        "arrival-wrist.png",
        "motion.npz",
    ):
        with pytest.raises(ValueError):
            station_replay.source({"role": "B_old_fit"}, name)


def test_matched_update_no_seed_or_future_leakage():
    cfg = scope.plan()["synthetic"]
    seed = cfg["seeds"][0]
    data = sample(6, seed)
    before = torch.random.get_rng_state().clone()
    a, ar = train(dict(cfg, steps=2), seed, "plain", False, data)
    b, br = train(dict(cfg, steps=2), seed, "both", False, data)
    assert ar["initial"] == br["initial"] and ar["fitted"] != br["fitted"]
    assert torch.equal(before, torch.random.get_rng_state())
    assert not a.training and not b.training
    seq = a.observe(data.past)
    first = a.observe(data.past.select(slice(0, 1)))
    assert torch.equal(first.last, seq.dynamic[:, 0])
