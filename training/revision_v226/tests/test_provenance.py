import json

import pytest

from training.revision_v226 import provenance as p


def test_pinned_chain_packet_coverage_and_read_only_rights():
    result = p.audit()
    json.dumps(result, allow_nan=False)
    assert len(result["signed_chain"]) == 26
    assert result["signed_chain"][-1]["head"] == p.HEAD
    assert (result["assigned"], result["parents"]) == (1936, 129)
    assert not result["new_fitting_authorized"] and not result["confirmation"]
    assert (result["archive"]["records"], result["archive"]["parents"]) == (42, 3)
    assert {role: (v["records"], v["parents"]) for role, v in result["practice"].items()} == {
        "A_fit": (28, 4), "B_old_fit": (56, 4), "route_fit": (42, 3)}


def test_tampered_offline_scope_rejected_before_following_child_paths(tmp_path, monkeypatch):
    plan = p.plan()
    plan["live_starts"] = 1
    f = tmp_path / "offline.json"
    f.write_text(json.dumps(plan))
    monkeypatch.setattr(p, "PLAN", f)
    with pytest.raises(ValueError, match="dependency"):
        p.plan()


def test_substitution_and_missing_assignment_refused():
    rows = p.assignments()
    cycle = next(iter(rows))
    rows[cycle][0]["role"] = "route_fit"
    with pytest.raises(ValueError, match="allocation"):
        p._chain(rows)
    rows[cycle].pop()
    with pytest.raises(ValueError, match="allocation"):
        p._chain(rows)


def test_tampered_source_signature_refused(monkeypatch):
    load = p.load

    def poisoned(path):
        data = load(path)
        if path.name == "place-demo-sources.json":
            data["records"][0]["source"]["payload"] = "1"*64
        return data

    monkeypatch.setattr(p, "load", poisoned)
    with pytest.raises(ValueError, match="Untrusted"):
        p._chain(p.assignments())


def test_unknown_key_and_stale_parent_refused(monkeypatch):
    monkeypatch.setattr(p, "PUBLIC", "0"*64)
    with pytest.raises(ValueError, match="allocation"):
        p._chain(p.assignments())
