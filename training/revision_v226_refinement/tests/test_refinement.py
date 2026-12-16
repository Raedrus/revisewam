"""Scope, invariance and refusal tests independent of forecast quality."""

import numpy as np
import pytest
import torch

from training.revision_v22.contracts import check, digest, load
from training.revision_v226_camera.readout import signed
from training.revision_v226_transfer import bridge, events
from training.revision_v226_refinement import conditional as cond
from training.revision_v226_refinement import (
    study,
    support,
    grips,
    scoring,
    envelope,
    menus,
    bundle,
    pack,
)


def test_trial_roles_and_locked_query():
    scm = study.read_scope()
    assert scm["query"] == signed(bridge.LOCK)["partition"]["query_sha"]
    assert scm["inputs"] == signed(bridge.LOCK)["partition"]["packet_sha"]
    assert not any(load(study.PLAN)["scope"].values())
    assert (
        digest(study.REPORT / "launch-01.source.txt")
        == signed(study.REPORT / "fit-scope.json")["files"][
            "training/revision_v226_refinement/study.py"
        ]
    )
    assert signed(study.FIT)["stamp"] < signed(menus.LOCK)["stamp"] < signed(menus.RESULT)["stamp"]


def test_exact_command_exchange():
    x = torch.randn(28, 22)
    commands = torch.cartesian_prod(torch.arange(7), torch.arange(1)).float()
    x[:, :2] = commands.repeat(4, 1)
    owner = torch.arange(4).repeat_interleave(7)
    x[:, 3] = owner.float()
    changed = cond.exchange(x, owner)
    assert torch.equal(cond.select(x, "prior"), cond.select(changed, "prior"))
    assert (owner != changed[:, 3]).all()
    assert torch.equal(changed[:, :2], x[:, :2])
    x[0, 1] = 4
    with pytest.raises(ValueError):
        cond.exchange(x, owner)


def test_no_visual_leak():
    x = torch.randn(12, 22)
    y = x.clone()
    y[:, 2:10] += 3
    y[:, 14:] += 9
    for arm in ("command", "restricted", "prior"):
        assert torch.equal(cond.select(x, arm), cond.select(y, arm))
    y[:, 10:14] += 1
    assert torch.equal(cond.select(x, "command"), cond.select(y, "command"))
    assert not torch.equal(cond.select(x, "prior"), cond.select(y, "prior"))
    z = x.clone()
    z[:, 14:] += 1
    assert torch.equal(cond.select(x, "vision"), cond.select(z, "vision"))
    with pytest.raises(ValueError):
        cond.select(x, "oracle")


def test_tilt_exact_parity_and_gradient():
    x = torch.randn(6, 22)
    valid = torch.tensor([[1, 1], [1, 0], [1, 0], [1, 1]], dtype=torch.bool)
    prior = cond.apply(cond.network(123), x, valid).detach()
    net = cond.network(133, True)
    same = cond.apply(net, x, valid, prior)
    assert torch.equal(same, prior)
    (-same[:, 0, 0].log().mean()).backward()
    assert net[-1].weight.grad.norm() > 0
    with torch.no_grad():
        net[-1].bias.fill_(1.5)
    assert torch.equal(cond.apply(net, x, valid, prior), prior)
    with torch.no_grad():
        net[-1].bias[1] = 3
    change = cond.apply(net, x, valid, prior)
    assert (change[:, 0, 1] > prior[:, 0, 1]).all()
    assert torch.equal(change[:, 1:], prior[:, 1:])
    with pytest.raises(ValueError):
        cond.apply(net, x, ~valid, prior)


def test_unsupported_mass_rejected():
    info, r = study.get(0)
    bad = r.astype("<f4")
    bad[..., 3, 1] = 0.25
    bad[..., 3, 0] = 0.75
    with pytest.raises(ValueError):
        study.decode(bad.tobytes(), info)


@pytest.mark.parametrize("k", range(4))
def test_original_basis_is_unchanged_and_splits_justified(k):
    info, r = study.get(k)
    prior, _ = bridge.predictions(k)
    assert info["original"] == prior["basis"]
    assert info["training_groups"].count(0) == prior["cells"][0]
    for j, item in enumerate(info["checks"]):
        assert item["split"] == info["valid"][j][1]
        if item["split"]:
            assert min(item["archive_parents"] + item["fit_parents"]) >= 2
        else:
            assert info["representatives"][j][0] == prior["basis"]["centres"][j]
            np.testing.assert_array_equal(r[..., j, 0], np.ones(r.shape[:-2]))
    data = signed(study.REPORT / f"training-{k}.json")
    assert len(data["trace"]) == 3
    for record in data["trace"]:
        for fold in range(4):
            assert record["reproduction"][str(fold)]["excluded"] == 7
            assert record["reproduction"][str(fold)]["train"] == 21


def test_mixture_does_not_renormalize_between_groups():
    rng = np.random.default_rng(19)
    p = rng.dirichlet(np.ones(4), size=(2, 3, 5, 7))
    r = rng.dirichlet(np.ones(2), size=(3, 7, 5, 7, 4))
    v = rng.random((2, 3, 5, 4, 2))
    v[:, :, :, :, 1] = v[:, :, :, :, 0]
    a = menus.combine(p, r, v)
    assert np.ptp(a, axis=3).max() == 0
    v[:, :, :, :, 1] = 0.2
    b = menus.combine(p, r, v)
    ref = np.einsum("csnag,smnagk,hsngk->hcsmna", p, r, v)
    np.testing.assert_allclose(b, ref, rtol=0, atol=2e-15)
    np.testing.assert_allclose(
        menus.combine(p[..., ::-1], r[..., ::-1, ::-1], v[..., ::-1, ::-1]), b, rtol=0, atol=1e-15
    )
    perm = [6, 3, 0, 4, 2, 5, 1]
    np.testing.assert_array_equal(
        menus.combine(p[..., perm, :], r[..., perm, :, :], v), b[..., perm]
    )
    with pytest.raises(ValueError):
        menus.combine(p * 0.5, r, v)


def test_no_dummy_credits_on_incomplete_menus():
    rows = signed(events.TRUTH)["route"]
    base = scoring.actions(rows)
    same = scoring.paired(rows, base, base)
    assert same["identified_gain_interval"] == [0, 0] and same["changed"] == 0
    new = (base + 1) % 7
    other = (base + 2) % 7
    assert scoring.paired(rows, new, other)["identified_gain_interval"] == [-42, 42]
    with pytest.raises(ValueError):
        scoring.branch_lookup(rows[:-1])
    with pytest.raises(ValueError):
        scoring.branch_lookup(rows + [rows[0]])


def test_replayed_starts_cannot_be_counted_as_distinct_rescues():
    r = load(scoring.RESULT)["heads"]["bilinear"]["forecasts"]["combined"]["scene"]
    d = r["versus"]["old_combined"]
    assert d["changed"] == d["proxy_wins"] == 4 and d["changed_new_executed"] == 0
    assert len({(x["previous_match"], x["current_match"]) for x in d["changed_rows"]}) == 1
    assert r["versus"]["continuous_command"]["changed"] == 0
    assert d["identified_gain_interval"] == [-3, 4]


def test_grip_labels_and_distances():
    info, _ = study.get(0)
    h = torch.tensor(info["representatives"])[:, 0]
    group, child, d = support.labels(h, info)
    assert torch.equal(group, torch.arange(4)) and not child.any() and not d.any()
    t = load(grips.FILE)
    assert sum(t["split_counts"]) == 5 and len(t["folds"]) == 4
    assert all(v["all"] == 42 and len(v["repeated"]) == 4 for v in t["folds"])


def test_possible_flips_do_not_imply_action_benefit():
    row = load(envelope.RESULT)["heads"]["bilinear"]["combined"]
    assert row["possible"] == 42 and row["change_weights"] == 0 and row["original_to_scene"] == 4
    for q in row["rows"]:
        assert len(q["margins"]) == 21
        assert all(x[2] == x[3] for x in q["margins"])


def test_network_tampering_is_fatal():
    body = signed(bundle.FILE)["weights"][0]
    a = bytearray((study.OUT / "tilt-0.bin").read_bytes())
    a[0] ^= 1
    with pytest.raises(ValueError):
        pack.restore(bytes(a), body["models"])
    with pytest.raises(ValueError):
        pack.restore(bytes(a) + b"1", body["models"])
