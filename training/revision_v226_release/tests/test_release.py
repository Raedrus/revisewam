import numpy as np
import pytest
from training.revision_v226_release import worker, model, score, shortcuts


def test_wire_denies_target_in_held_payload():
    x = bytes(worker.WIDTH)
    y = np.array([0.0, np.nan], "<f4").tobytes()
    fields, t = worker.decode(x, False)
    assert [v.shape for v in fields] == list(model.SHAPES) and t.size == 0
    fields, t = worker.decode(x + y, True)
    assert t[0] == 0 and np.isnan(t[1])
    with pytest.raises(ValueError):
        worker.decode(x + y, False)
    with pytest.raises(ValueError):
        worker.decode(x, True)
    with pytest.raises(ValueError):
        worker.decode(x + b"IO", False)


def test_denied_modules():
    for mod in (
        "sim.scene",
        "training.revision_v225.port",
        "training.revision_v226_camera.sources",
        "training.revision_v22.joint_audit",
    ):
        with pytest.raises(PermissionError):
            worker.guard("import", (mod,))
    for event in ("open", "socket.__new__", "subprocess.Popen", "os.listdir"):
        with pytest.raises(PermissionError):
            worker.guard(event, ())


def test_old_fit_role_outputs_and_parent_counts():
    src = score.signed(score.SOURCE)
    assert len(src["inputs"]) == 56 and len(src["folds"]) == 4 and src["source_role"] == "B_old_fit"
    held = []
    for f in src["folds"]:
        assert len(f["fit"]) == 42 and len(f["held"]) == 14 and not set(f["fit"]) & set(f["held"])
        assert not any(src["inputs"][i]["parent"] == f["parent"] for i in f["fit"])
        held += f["held"]
    assert sorted(held) == list(range(56))


def test_encoder_is_fixed_after_learning():
    rng = np.random.default_rng(33)
    train = tuple(rng.normal(size=(8, i)) for i in (10, 8))
    enc = model.Encoder.learn(train)
    x = tuple(rng.normal(size=(5, i)) for i in (10, 8))
    expected = enc(x)
    for z in train:
        z[:] = -5000
    np.testing.assert_array_equal(enc(x), expected)
    x[1][3] += 1000
    np.testing.assert_array_equal(enc(x)[:3], expected[:3])
    assert all(w.shape[-1] == 4 for w in enc.basis)
    with pytest.raises(ValueError):
        model.Encoder.learn((np.zeros((9, 9)),))


def test_inactive_inputs_removed():
    h = np.arange(16).reshape(4, 4)
    v = h + 1
    for a in model.ARMS[:5]:
        x = model.design(h, v, a)
        assert (
            x.shape[1] == {"constant": 1, "hand": 5, "station": 5, "additive": 9, "bilinear": 25}[a]
        )
        if a in ("constant", "hand"):
            np.testing.assert_array_equal(x, model.design(h, v * 99, a))
        if a in ("constant", "station"):
            np.testing.assert_array_equal(x, model.design(h * 99, v, a))


def test_conditional_loss_excludes_skipped_withdrawal():
    x = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    y = np.array([0.0, np.nan, 1.0])
    np.testing.assert_array_equal(model.newton(x, y), model.newton(x[[0, 2]], y[[0, 2]]))
    with pytest.raises(ValueError):
        model.eligible(np.array([[1, 1], [1, 1], [0, np.nan]]))
    with pytest.raises(ValueError):
        model.eligible(np.array([[1, 1], [1, 0], [0, 0]]))


def test_conditional_ensemble_mixture():
    q = np.array([[[[0.9, 0.1]]], [[[0.1, 0.9]]]])
    assert score.probability(q)[0, 0].tolist() == pytest.approx([0.5, 0.18, 0.09])
    assert score.proper(np.array([0.25, 0.5]), np.array([1.0, np.nan]))["brier"] == 0.5625


def test_lexical_order_cannot_win_tie():
    z = score.ranking(
        np.full(4, 0.2), np.array([0.0, 1.0, 0.0, 1.0]), np.array(["a", "a", "b", "b"])
    )
    assert z == dict(pairs=2, credit=1.0, rate=0.5)


def test_ceiling_includes_every_order():
    beats = np.zeros((7, 7), int)
    beats[0, 1] = beats[1, 2] = beats[2, 0] = 1
    assert shortcuts.upper(beats) == 2
    beats[2, 0] = 0
    beats[0, 2] = 4
    assert shortcuts.upper(beats) == 6


def test_one_image_control_blocks_photo_shortcut():
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    q = np.broadcast_to(y, (7, 7))
    a = shortcuts.test_views(q, y, "one_station")
    b = shortcuts.test_views(q, y, "one_hand")
    assert a[0] / a[1] == 0.5 and b[0] / b[1] == 1.0


def test_full_condition_controls_and_missingness():
    stats = score.audit()
    for v in stats["arms"].values():
        assert v["withdrawal"]["n"] == v["opening"]["positive"] == 18
        assert v["opening"]["n"] == v["joint"]["n"] == 56
        assert len(v["parents"]) == 4 and v["same_rack_ranking"]["pairs"] == 76
