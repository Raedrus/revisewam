"""Unit and denial checks. These require no fresh sensor or outcome files."""

import copy
from collections import Counter
import numpy as np
import pytest
import torch
from training.revision_v22.contracts import load, PANEL, digest
from training.revision_v226_transfer.forecast import Standard
from training.revision_v226_redesign import (
    codec,
    learn,
    visual as v,
    metrics as m,
    protocol as host,
)
from training.revision_v226_redesign import registration as reg, lineage, capture


def generated():
    rng = np.random.default_rng(27)
    x = rng.normal(size=(56, v.WIDTH)).astype("<f4")
    cmd = np.asarray([a.normalized() for a in PANEL])
    x[:, v.DIM + 5 : v.DIM + 7] = np.tile(np.repeat(cmd, 2, axis=0), (4, 1))
    owners = np.repeat(np.arange(4, dtype=np.uint8), 14)
    y = rng.normal(size=(56, 4, 4))
    basis = rng.normal(size=(4, 5, 4))
    basis[:, 0] = 1.0
    return x, y, owners, basis


def design():
    rows = load(reg.REG)["rows"]
    fit = rows[:84]
    observed = [
        dict(slot=r["slot"], index=reg.config()["panel_mm"].index(r["goal"]), available=True)
        for r in fit[:1]
    ]
    goals = load(reg.PLAN)["panel_mm"]
    observed.extend(
        dict(slot=r["slot"], index=goals.index(r["goal"]), available=True) for r in fit[1:]
    )
    return fit, observed


def test_pairs_and_reference_partition():
    cfg = reg.config()
    rows = load(reg.REG)["rows"]
    assert rows == reg.assign(cfg)
    assert len({r["slot"] for r in rows}) == len(rows) == 196
    assert not set(tuple(r["jitter"]) for r in rows) & set(
        tuple(r["jitter"]) for r in load(reg.old.REG)["rows"]
    )
    train, transfer = rows[:84], rows[84:]
    assert all(r["layout"] == "tray" and r["role"] == "A_fit" for r in train)
    assert all(r["layout"] in ("IO", "OI") and r["role"] == "intervention_test" for r in transfer)
    assert len({r["group"] for r in rows}) == 8
    assert {r["group"] for r in train}.isdisjoint(r["group"] for r in transfer)
    assert Counter((r["layout"], r["mode"]) for r in transfer) == {
        (l, f): 28 for f in ("free", "flat2") for l in ("IO", "OI")
    }
    assert len({(r["group"], r["layout"], tuple(r["goal"]), r["mode"]) for r in transfer}) == 112


def test_matched_inputs_equal_budget_and_no_third_row():
    r, o = design()
    groups = host.complete(r, o)
    free, balanced = (host.assign(groups, d) for d in host.DIETS)
    assert set(free) & set(balanced) == {i for i, row in enumerate(r) if row["take"] == "F0"}
    assert len(free) == len(balanced) == 56
    assert {r[i]["mode"] for i in free} == {"free"}
    assert Counter(r[i]["mode"] for i in balanced) == {"free": 28, "flat2": 28}
    assert all(
        r[i]["goal"] == r[j]["goal"] and r[i]["group"] == r[j]["group"]
        for i, j in zip(free, balanced)
    )
    assert {r[i]["take"] for i in free} == {"F0", "F1"}
    assert {r[i]["take"] for i in balanced} == {"F0", "S"}


def test_abort_removes_entire_triplet_from_both_and_charge_stays():
    r, o = design()
    o[3]["available"] = False
    groups = host.complete(r, o)
    assert sum(x["eligible"] for x in groups) == 27 and len(groups) == 28
    for d in host.DIETS:
        sel = host.assign(groups, d)
        assert len(sel) == 54 and not any(
            r[i]["goal"] == r[3]["goal"] and r[i]["group"] == r[3]["group"] for i in sel
        )
    r[4]["role"] = "intervention_test"
    with pytest.raises(ValueError):
        host.complete(r, o)


def test_role_denial():
    with pytest.raises(ValueError):
        lineage.authorize(None, [], "confirm")
    with pytest.raises(ValueError):
        host.path("../test")
    with pytest.raises(ValueError):
        host.assign([], "all")
    with pytest.raises(ValueError):
        capture.pending([], 5)


def test_pair_order_preserves_the_projector():
    x, *_ = generated()
    eye = v.projection(x[:, :64])
    other = v.projection(x.reshape(-1, 2, x.shape[1])[:, ::-1].reshape(x.shape)[:, :64])
    np.testing.assert_allclose(eye.basis[0], other.basis[0], atol=1e-11)
    a = x[:, :64].astype(float)
    offsets = np.random.default_rng(2).normal(size=(28, 64)).repeat(2, axis=0)
    altered = v.projection(a + offsets)
    np.testing.assert_allclose(eye.basis[0], altered.basis[0], atol=1e-11)


def test_visual_and_measured_height_are_separate():
    raw, *_ = generated()
    projection = v.Visual.fit(raw)
    d = raw[:3].copy()
    d[:, v.DIM] += 1.0
    a = projection.encode(raw[:3])[:, 0]
    b = projection.encode(d)[:, 0]
    for name in ("G", "P", "C"):
        np.testing.assert_array_equal(v.channels(a, name), v.channels(b, name))
    for name in ("GZ", "PZ", "Z"):
        np.testing.assert_array_equal(v.channels(a, name)[:, :22], v.channels(b, name)[:, :22])
        assert (v.channels(a, name)[:, -1] != v.channels(b, name)[:, -1]).all()
    d = raw[:3].copy()
    d[:, : v.DIM] += 2
    c = projection.encode(d)[:, 0]
    for name in ("C", "Z"):
        np.testing.assert_array_equal(v.channels(a, name), v.channels(c, name))
    assert not np.array_equal(v.channels(a, "PZ"), v.channels(c, "PZ"))


def test_inherited_global_projection_and_single_observation_path():
    raw, *_ = generated()
    norm = v.Visual.fit(raw)
    key, _, goal, dyn = v.unpack(raw)
    previous = Standard.fit(key, goal, np.repeat(dyn[:, :, None], 5, axis=2))
    z = previous.apply(key, goal, np.repeat(dyn[:, :, None], 5, axis=2))
    current = norm.encode(raw)
    np.testing.assert_allclose(
        v.channels(current[:, 0], "G")[:, :22], z[:, 0, 0].numpy(), atol=1e-5
    )
    np.testing.assert_allclose(current[0], norm.encode(raw[:1])[0], atol=1e-6)
    with pytest.raises(ValueError):
        v.unpack(np.c_[raw, np.ones((56, 1), np.float32)])


def test_status_of_prior_and_swap():
    raw, *_ = generated()
    x = v.Visual.fit(raw).encode(raw)[:, 0]
    p = v.channels(x, "PZ")
    np.testing.assert_array_equal(p, v.exchange(v.exchange(p)))
    assert np.array_equal(v.exchange(p)[:, :2], p[:, :2])
    assert not v.channels(x, "C")[:, 2:].any()
    net = learn.model(71, True)
    assert torch.count_nonzero(net(torch.from_numpy(p))) == 0
    p[0, 0] += 1.0
    with pytest.raises(ValueError):
        v.exchange(p)


def test_prediction_has_no_pair_dependency_and_regression_sign():
    x, y, *_ = generated()
    z = v.Visual.fit(x).encode(x)[:, 1]
    for key in v.FEATURES:
        d = v.design(z, key)
        w, lam = v.regression(d, y[:, 0])
        ix = np.arange(56).reshape(-1, 2)[:, ::-1].reshape(-1)
        flipped, _ = v.regression(d[ix], y[ix, 0])
        np.testing.assert_allclose(w, flipped)
        assert lam > 0 and np.array_equal(v.design(z[:1], key)[0], d[0])
        assert w.shape[0] == d.shape[1]


def test_bad_training_cells_are_blocked():
    x, y, g, b = generated()
    learn.validate(x, y, g, b)
    x[0, v.DIM + 5] += 0.1
    with pytest.raises(ValueError):
        learn.validate(x, y, g, b)
    with pytest.raises(ValueError):
        learn.validate(x[:40], y[:40], g[:40], b)
    with pytest.raises(ValueError):
        v.projection(np.zeros((24, 21)))
    with pytest.raises(ValueError):
        codec.decode(bytes(codec.SIZE + 1))


def test_factorial_sign_and_null():
    f = {k: 2.0 for k in m.NAMES}
    a = m.factorial(f, f.copy())
    assert a["joint"]["interaction"] == a["visual"]["full"] == 0.0
    d = dict(f, G=1.8, P=1.1, PZ=0.9)
    a = m.factorial(f, d)
    assert a["balance"]["G"] == pytest.approx(0.2)
    assert a["visual"]["interaction"] == pytest.approx(0.7)
    assert a["joint"]["full"] == pytest.approx(1.1)


def test_first_average_members_then_losses_not_reader_coordinates():
    y = np.zeros((2, 4, 4))
    x = np.zeros((2, 2, 4, 3, len(m.NAMES), 4))
    x[:, :, ::2] = 1.0
    x[:, :, 1::2] = -1.0
    assert np.all(m.scores(x, y)[0] == 1.0)
    x[:, :, :, 0] = 1.0
    x[:, :, :, 1] = -1.0
    x[:, :, :, 2] = 0.0
    assert not m.scores(x, y)[0].any()


def test_repeated_starts_cannot_reweight_parent():
    x = np.ones((3, 2, 4, len(m.NAMES)))
    x[0] = 0.0
    answer = m.panel(x, [0, 1, 2], [0, 1, 1])
    assert answer["arms"]["free"]["G"] == 0.5


def test_start_match_does_not_consult_outcome():
    a = dict(xyz=[0, 0, 0], axis=[1.0, 0], initial_joints=[0] * 9)
    b = dict(a, xyz=[0, 0, 0.002], code="excluded")
    assert m.matching(a, b, reg.config()["matching"])["matched"]
    b["xyz"] = [0.003, 0, 0]
    assert not m.matching(a, b, reg.config()["matching"])["matched"]
