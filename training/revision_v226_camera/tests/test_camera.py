from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from training.revision_v22.contracts import Observation22, load, digest
from training.revision_v22.controller import pack, unpack
from training.revision_v226_camera import (
    protocol as p,
    capture,
    sources,
    predictor,
    metrics,
    reach,
    cross_worker,
    dependence,
)
from training.revision_v226_camera.readout import signed


def test_crossed_nuisance_changes_only_levels():
    low = np.arange(7, dtype=float) / 20
    high = low + 0.3
    r = metrics.contrast(low, high, low, high)
    assert r["fixture"] < 1e-14 and r["fixture_level"] == pytest.approx(0.3)
    assert r["pickup"] == r["fixture_flips"] == 0


def test_factorial_crosses_both_orders():
    a = np.array([0.2, 0.5, 0.4])
    b = np.array([0.6, 0.1, 0.3])
    x = metrics.contrast(a, b, a, b)
    assert x["fixture_flips"] == 2 and x["pickup_flips"] == 0
    y = metrics.contrast(a, a, b, b)
    assert y["fixture_flips"] == 0 and y["pickup_flips"] == 2
    assert x["whole"] == y["whole"] and x["fixture"] == y["pickup"]
    assert metrics.winner([0, 0]) is None and metrics.winner([1, 1]) == 0


def test_pair_census():
    rows = list(metrics.pairs())
    assert len(set(rows)) == 24
    for kind, num in zip(metrics.KINDS, (12, 6, 6), strict=True):
        assert sum(k == kind for k, _, _ in rows) == num
        for k, a, b in rows:
            if k == kind:
                assert sum(x != y for x, y in zip(a, b)) == 1


def test_registered_population():
    rows, book = p.registered()
    assert len(book.parents) == 6 and len(rows) == 24
    for g in book.parents:
        x = [r for r in rows if r["group"] == g]
        assert {(r["layout"], r["mode"]) for r in x} == set(
            product(("IO", "OI"), ("flat2", "free"))
        )
        assert len({tuple(r["jitter"]) for r in x}) == 1
        assert all(r["gap"] is None for r in x)
    b = p.prov._book(p.NAME, rows, p.history(), p.REPORT)
    with pytest.raises(ValueError):
        b.authorize(
            "intervention_test", "fit", "route", list(b.slots), cycle=p.NAME, expected=b.head
        )


def test_wire_has_no_id_or_label():
    row = load(p.REG)["rows"][0]
    o = sources.read(row["slot"], 0)
    assert unpack(pack(o), None).key() == o.key()
    with pytest.raises(ValueError):
        unpack(pack(o) + b"IO", None)
    with pytest.raises(ValueError):
        cross_worker.decode(b"x" * (cross_worker.LENGTH + 1))


@pytest.mark.parametrize(
    "event", ["open", "os.listdir", "os.fork", "os.scandir", "socket.connect", "subprocess.Popen"]
)
def test_worker_io_denied(event):
    with pytest.raises(PermissionError):
        predictor.guard(event, ())


def test_direct_invalid_import():
    for module in (
        "sim.scene",
        "isaaclab",
        "training.revision_v2.visual_judge",
        "training.revision_v22.release_ledger",
    ):
        with pytest.raises(PermissionError):
            predictor.guard("import", (module,))


def test_joint_mismatch_charged(tmp_path, monkeypatch):
    monkeypatch.setattr(capture, "STORE", tmp_path)
    row = load(p.REG)["rows"][0]
    env = SimpleNamespace(
        rest=torch.zeros(1, 9),
        prepare=lambda _: np.zeros((5, 9), np.float32),
        capture=lambda: ({}, np.ones(9, np.float32)),
    )
    with pytest.raises(ValueError, match="joint"):
        capture.capture(env, row, load(p.PLAN))
    folder = tmp_path / row["slot"]
    assert (folder / "started.json").is_file() and not (folder / "seal.json").exists()
    with pytest.raises(FileExistsError):
        capture.capture(env, row, load(p.PLAN))


def test_masked_eligibility_and_signed_data():
    y = np.array([[1.0, 0.0], [0.0, np.nan]] * 28)
    assert not dependence.labels(y)[:, 1].any()
    y[1, 1] = 0.0
    with pytest.raises(ValueError):
        dependence.labels(y)


def test_balanced_variance():
    a = np.arange(28, dtype=float)
    for i, t in enumerate(
        (
            np.tile(a[:, None], (1, 28)),
            np.tile(a[None], (28, 1)),
            np.outer(a - a.mean(), a - a.mean()),
        )
    ):
        result = dependence.decomposition(t)
        assert result[i] > 0 and np.count_nonzero(result) == 1


@pytest.mark.parametrize("cap", [1, 2, 4, 16, 256])
def test_exact_tilt_matches_corner_enumeration(cap):
    rng = np.random.default_rng(226)
    raw = rng.random((5, 4))
    raw[0, 1] = 0
    p = raw / raw.sum(-1, keepdims=True)
    q = rng.random((5, 4))
    q[0, 1] = 1.0
    vals = []
    for z in product((1, cap), repeat=4):
        mass = p * z
        vals.append((mass * q).sum(-1) / mass.sum(-1))
    lo, hi = reach.conditional_bound(p, q, cap)
    np.testing.assert_allclose(lo, np.min(vals, axis=0), rtol=0, atol=1e-14)
    np.testing.assert_allclose(hi, np.max(vals, axis=0), rtol=0, atol=1e-14)


def test_structural_zeros_and_invalid_perturbations():
    lo, hi = reach.conditional_bound([0.0, 1.0], [1.0, 0.2], 256)
    assert lo == pytest.approx(0.2) and hi == pytest.approx(0.2)
    for p, cap in (([0.4, 0.4], 2), ([0.0, 1.0], 0.1), ([0.7, 0.3], np.inf)):
        with pytest.raises(ValueError):
            reach.conditional_bound(p, [0.2, 0.3], cap)


def test_shared_response_preserves_aliases():
    p = np.array([[[0.1, 0.9], [0.1, 0.9], [0.8, 0.2]]])
    u = reach.shared_response(p, np.ones((1, 3)), 0)
    np.testing.assert_allclose(u, [0.0, 0.0, 0.7])
    for w in range(3):
        actual = np.max([p[0] @ v - (p[0] @ v)[w] for v in product((0.0, 1.0), repeat=2)], axis=0)
        np.testing.assert_allclose(actual, reach.shared_response(p, np.ones((1, 3)), w))


def test_signed_result_tamper(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"body":{"forged":true},"signature":"' + "00" * 64 + '"}')
    with pytest.raises(ValueError):
        signed(path)
