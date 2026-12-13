"""Checks against the restored historical training/development archive only."""
from dataclasses import replace
import json

import numpy as np
import pytest

from training.revision_study import pairs


@pytest.fixture(scope="module")
def archive():
    return pairs.inventory()


@pytest.fixture(scope="module")
def report(archive):
    return pairs.support(archive)


def test_membership(archive):
    summary = archive.summary()
    assert summary["counts"] == {"pickups": {"train": 144, "development": 36},
                                 "nests": {"train": 224, "development": 96}}
    assert json.loads(json.dumps(summary))["digest"] == summary["digest"]
    assert sum(t.source == pairs.GUIDE for t in archive.nests.values()) == 64
    a = archive.pickups["dce196d34861759aa319"]
    b = archive.nests["d771468ef5aa4835a940"]
    assert a.group == "e8d9955f38ec980ac6e7" and a.command == -12
    assert b.group == "1801327ff6d197b898e8" and b.command is None
    with pytest.raises(TypeError):
        archive.pickups["x"] = a


@pytest.mark.parametrize("field", ["session", "group"])
def test_pool_disjoint(archive, field):
    rows = dict(archive.nests)
    train, dev = (next(t for t in rows.values() if t.split == s) for s in pairs.SPLITS)
    rows[dev.trial_id] = replace(dev, **{field: getattr(train, field)})
    with pytest.raises(ValueError, match="crosses splits"):
        pairs.Inventory(archive.pickups, rows)


def test_input_integrity(monkeypatch):
    real = pairs._hash

    def checked(path):
        assert path.name != "labels.json" and "settled" not in path.name
        return "0"*64 if path.name == "arrival-wrist.png" else real(path)

    monkeypatch.setattr(pairs, "_hash", checked)
    with pytest.raises(ValueError, match="input hash"):
        pairs.inventory()


def test_historical_coverage(archive, report):
    assert report["counts"]["pickups"]["train"]["retained"] == 103
    assert report["counts"]["pickups"]["development"]["retained"] == 27
    assert report["counts"]["nests"]["development"]["retained"] == 87
    assert len([row for row in report["exclusions"] if row["pool"] == "pickups"]) == 12
    for key in ("pickups", "nests"):
        for tid, result in report[key].items():
            observed = getattr(archive, key)[tid]
            reference = archive.nests[result["reference_id"]]
            assert reference.split == "train" and observed.session != reference.session
            assert observed.stratum == reference.stratum
            assert result["eligible"] == (result["distance"] <= result["threshold"])


def _schedule(data, report, split="train", seed=1):
    return pairs.schedule(data, report, seed=seed, teacher_digest="a"*64, split=split, epochs=2)


@pytest.mark.parametrize("split,retained,steps", [("train", 103, 7), ("development", 27, 2)])
def test_schedule(archive, report, split, retained, steps):
    run = _schedule(archive, report, split)
    assert run == _schedule(archive, json.loads(json.dumps(report)), split)
    assert run["rows"] != _schedule(archive, report, split, 2)["rows"]
    assert run["steps"] == steps * 2 and len(run["rows"]) == retained * 2
    for epoch in range(2):
        ids = [r["pickup_id"] for r in run["rows"] if r["epoch"] == epoch]
        assert sorted(ids) == sorted(run["eligible_pickups"])
    for row in run["rows"]:
        a, b = archive.pickups[row["pickup_id"]], archive.nests[row["nest_id"]]
        assert a.split == b.split == split and a.stratum == b.stratum
        assert report["pickups"][a.trial_id]["eligible"]
    rejected = {(pid, nid) for r in run["rejections"] for pid in r["pickup_ids"] for nid in r["nest_ids"]}
    expected = {(a.trial_id, b.trial_id) for a in archive.pickups.values() for b in archive.nests.values()
                if a.split == b.split == split and
                (not report["pickups"][a.trial_id]["eligible"] or a.stratum != b.stratum)}
    assert rejected == expected


def test_development_independence(archive, monkeypatch):
    def fake(t):
        value = float(int(t.trial_id, 16) % 100003)
        if t.split == "development":
            value += shift
        return np.array([value]), np.array([value/2])

    monkeypatch.setattr(pairs, "_arrival", fake)
    shift = 0
    before = pairs.support(archive)
    shift = 1e9
    after = pairs.support(archive)
    assert before["strata"] == after["strata"]
    assert _schedule(archive, before)["rows"] == _schedule(archive, after)["rows"]
    assert after["counts"]["pickups"]["development"]["retained"] == 0
    assert not _schedule(archive, after, "development")["rows"]


def test_invalid_support(archive, report):
    edited = json.loads(json.dumps(report))
    edited["pickups"].pop(next(iter(archive.pickups)))
    with pytest.raises(ValueError, match="Support"):
        _schedule(archive, edited)
    with pytest.raises(ValueError, match="configuration"):
        _schedule(archive, report, "confirmation")
