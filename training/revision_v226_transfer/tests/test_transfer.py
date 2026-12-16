import numpy as np
import pytest
import torch

from training.revision_v22.contracts import check, digest, serial, load
from training.revision_v226_camera.readout import signed
from training.revision_v226_transfer import (
    before,
    bridge,
    dispatch,
    distortion,
    events,
    export,
    forecast,
    pairs,
    pickup,
    protocol,
    reader,
    response,
    runtime,
    score,
    sense,
    stable,
)


def test_roles_remain_disjoint():
    groups = protocol.registered()
    assert {k: len(v) for k, v in groups.items()} == {"B_old_fit": 56, "A_fit": 28, "route_fit": 42}
    seen = set()
    for k, rows in groups.items():
        current = {x["parent"] for x in rows}
        assert all(x["role"] == k for x in rows)
        assert not current & seen
        seen.update(current)
    assert len(seen) == 11
    assert not any(load(protocol.PLAN)["scope"].values())


def test_readout_has_no_extra_fields():
    with pytest.raises(ValueError):
        reader.decode_hand(bytes(reader.nbytes(reader.widths(reader.HAND)) + 1))
    with pytest.raises(ValueError):
        pickup.hand_arrays(bytes(pickup.HAND_SIZE * 4) + b"IO", 1)
    with pytest.raises(ValueError):
        response.station_input(bytes(4 * response.COUNT * response.VISION_SIZE - 1))
    with pytest.raises(ValueError):
        sense.unpack_prefix(bytes(4 * sense.N) + b"GOAL")
    with pytest.raises(ValueError):
        pickup.decode_starts(bytes(42 * pickup.MENU * 4 + 1))
    with pytest.raises(ValueError):
        export.restore(bytes(export.LENGTH + 1), {})


def test_counterbalanced_ownership():
    assert pickup.group_indices(bytes([0, 1, 0, 1]), 4, 2).tolist() == [0, 1, 0, 1]
    with pytest.raises(ValueError):
        pickup.group_indices(bytes([0, 0, 0, 1]), 4, 2)
    with pytest.raises(ValueError):
        pickup.group_indices(bytes([0, 1, 2, 3]), 4, 3)


def test_sibling_feature_changes_do_not_move_own_input():
    rng = np.random.default_rng(12)
    arr = rng.uniform(size=sense.N).astype("<f4")
    original = bridge.descriptors(arr.tobytes(), 3)
    key, goal, arm = sense.unpack_prefix(arr.tobytes())
    z = arm.copy()
    z[:, :, 1] += 21.0
    other = key.tobytes() + goal.tobytes() + z.tobytes()
    assert bridge.descriptors(other, 3) == original
    assert bridge.descriptors(other, 1) != bridge.descriptors(arr.tobytes(), 1)
    with pytest.raises(ValueError):
        bridge.descriptors(other, -1)


def test_pca_no_held_parent_adaptation():
    rng = np.random.default_rng(491)
    x = rng.normal(size=(14, 12288)).astype("f")
    y = rng.normal(size=(14, 6)).astype("f")
    z = rng.normal(size=(14, 3, 5, 12)).astype("f")
    normal = forecast.Standard.fit(x[:10], y[:10], z[:10])
    seen = normal.apply(x[10:], y[10:], z[10:])
    x[12] *= -0.9
    z[12, :] = 0
    new = normal.apply(x[10:], y[10:], z[10:])
    assert torch.equal(new[:2], seen[:2]) and torch.equal(new[3:], seen[3:])
    assert not torch.equal(new[2], seen[2])


def test_frozen_grip_support_fails_without_two_parents():
    codes = torch.eye(4).repeat_interleave(3, 0)
    ownership = torch.arange(4).repeat_interleave(3)
    report = pickup.support(codes, ownership)
    assert not report["eligible"] and pickup.targets(codes, report) is None
    assert pickup.support(codes, torch.arange(3).repeat(4))["eligible"]


def test_feature_ablation_no_hidden_dynamics():
    g = torch.Generator().manual_seed(24)
    x = torch.randn(17, 22, generator=g)
    y = x.clone()
    y[:, 10:] += 2
    for arm in ("command", "vision"):
        assert torch.equal(forecast.blocks(x, arm), forecast.blocks(y, arm))
    assert not torch.equal(forecast.blocks(x, "combined"), forecast.blocks(y, "combined"))
    y[:, 2:10] += 4
    assert torch.equal(forecast.blocks(x, "command"), forecast.blocks(y, "command"))
    with pytest.raises(ValueError):
        forecast.blocks(x, "choose_best")


def test_command_order_and_held_packet():
    data = np.arange(42 * sense.N, dtype=np.float32).reshape(42, -1)
    key, goals, pred = pickup.decode_starts(data.tobytes())
    for i in (0, 7, 29, 41):
        k, g, m = sense.unpack_prefix(data[i].tobytes())
        for j in range(7):
            assert np.array_equal(key[i * 7 + j], k)
            assert np.array_equal(goals[i * 7 + j], g[j])
            assert np.array_equal(pred[i * 7 + j], m[:, :, j, :])


def test_shared_tie_is_bit_exact():
    p = np.array([[0.001, 0.034, 0.069, 0.896], [0.5, 0.5, 0, 0], [0, 0, 0, 1]], dtype="f").astype(
        float
    )
    q = np.full((4,), 0.41)
    assert np.array_equal(stable.expected(p, q), np.array([0.41] * 3))
    for row in p:
        assert runtime.expectation(row.tolist(), q.tolist()) == 0.41
    fixed = load(stable.FILE)
    assert fixed["primary_changed"] == 0 and fixed["changed"] == 85
    for i in (0, 2):
        assert not np.asarray(fixed["corrected_choices"])[:, i].any()


def test_ordinary_mixture_respects_permutation():
    rng = np.random.default_rng(118)
    p = rng.dirichlet(np.ones(4), 250)
    q = rng.uniform(size=p.shape)
    vals = stable.expected(p, q)
    np.testing.assert_allclose(vals, (p * q).sum(-1), rtol=0, atol=1e-15)
    idx = [3, 1, 0, 2]
    np.testing.assert_allclose(vals, stable.expected(p[:, idx], q[:, idx]), rtol=0, atol=1e-15)
    for u, v, res in zip(p, q, vals, strict=True):
        assert runtime.expectation(u.tolist(), v.tolist()) == pytest.approx(res, abs=1e-15)
    for corrupt in (
        [0, 0, 0, 0],
        [-0.1, 0.1, 0.5, 0.5],
        [0.2, 0.2, 0.2, 0.2],
        [0.3, 0.3, 0.4, np.nan],
    ):
        with pytest.raises(ValueError):
            stable.expected(np.array(corrupt), q[0])
        with pytest.raises(ValueError):
            runtime.expectation(corrupt, q[0].tolist())


def test_swaps_keep_shared_context_and_direction():
    a = np.array([0.1, 0.8, 0.5])
    b = np.array([0.1, 0.7, 0.4])
    q = (a[:, None] + b[None, :]) / 2
    row = pairs.swap(q, 1, 0)
    assert row["common_station"] == pytest.approx((a[1] - a[0]) / 2)
    assert row["common_hand"] == pytest.approx((b[1] - b[0]) / 2)
    assert row["factual"] == pytest.approx(row["common_hand"] + row["common_station"])
    labels = [dict(slot=str(i), joint=k) for i, k in enumerate([0, 1, None])]
    actual = pairs.matched(labels, q, [(0, 1), (1, 2)])
    assert actual["discordant"] == 1 and actual["unknown_or_ineligible"] == 1
    assert actual["both_station_directions"] == 1


def test_alias_bound_and_preservation_of_missingness():
    records = signed(events.TRUTH)
    r = records["route"]
    assert len(pairs.group(r, "repeats")) == 42
    assert len(pairs.group(r, "across")) == 126
    assert len(pairs.group(r, "racks")) == 21
    splits = signed(protocol.OLD / "source.json")["folds"]
    counts = []
    for fold in splits:
        group = [records["old"][i] for i in fold["held"]]
        assert len({x["parent"] for x in group}) == 1
        counts.append(len(pairs.group(group + r, "repeats", 14)))
    assert counts == [42, 42, 42, 42] and sum(counts) == 168
    assert all(x["withdrawal"] is None for x in r if not x["opening"])
    assert sum(x["withdrawal"] is not None for x in r) == 12
    result = load(distortion.FILE)
    assert result["ceiling"] == {"groups": 6, "best_constant": 3, "best_layout": 6, "envelope": 6}
    assert all(
        len(s["repeated_pairs"]) == 4 and all(p["same"] for p in s["repeated_pairs"])
        for s in result["groups"]
    )


def test_frozen_scores_match_released_orders():
    d = load(score.FILE)
    primary = d["post"]["bilinear"]["joint"]
    assert primary["across"]["discordant"] == 58 and primary["across"]["factual"]["credit"] == 57
    assert (
        primary["repeats"]["discordant"] == 4
        and primary["repeats"]["common_station"]["credit"] == 1
    )
    assert primary["secondary"]["pairs"] == 168
    assert d["reset"]["four"]["bilinear"]["combined"]["versus_vision"] == 0
    assert d["post"]["station"]["joint"]["repeats"]["common_station"]["ties"] == 4
    assert not any(d[k] for k in ("seating", "revision", "motion"))


def test_causal_hash_chain_and_commitments():
    from training.revision_v226_transfer import after, controls, factual, reissue

    chronology = [
        signed(p)["stamp"]
        for p in (
            protocol.AUTH,
            protocol.PREFIX,
            reissue.LOCK,
            reissue.MODELS,
            bridge.LOCK,
            bridge.PRED,
            before.LOCK,
            before.DECISIONS,
            after.LOCK,
            after.POST,
            controls.CROSSED,
            events.TRUTH,
            dispatch.LOCK,
            dispatch.RESULT,
            factual.PROOF,
        )
    ]
    assert all(a < b for a, b in zip(chronology, chronology[1:]))
    for k in range(4):
        assert (
            signed(protocol.OLD / f"fold-{k}.json")["state"]
            == signed(reissue.MODELS)["models"][k]["state"]
        )
        assert (
            signed(bridge.LOCK)["stamp"]
            < signed(protocol.REPORT / f"pickup-fit-{k}.json")["stamp"]
            < signed(bridge.PRED)["stamp"]
        )


def test_journal_tamper_and_factual_scope(tmp_path):
    from training.revision_v226_transfer.factual import PROOF

    trace = signed(dispatch.RESULT)
    meta = signed(dispatch.LOCK)
    assert (
        len(trace["records"]) == 42 and trace["exact_choices"] and trace["max_score_error"] < 1e-6
    )
    wrong = tmp_path / "receipt.jsonl"
    original = (dispatch.PATH / "00.jsonl").read_bytes()
    wrong.write_bytes(original.splitlines(keepends=True)[0])
    with pytest.raises(ValueError):
        dispatch.receipt(wrong, meta["model"], trace["heads"][0])
    proof = signed(PROOF)
    assert proof["matched"] == 7 and proof["ticks"] == 1762 and proof["new_executions"] == 0
    assert all(
        (x["selected"] == x["recorded"]) == x["same_goal"] == (x["commands"] > 0)
        for x in proof["items"]
    )
