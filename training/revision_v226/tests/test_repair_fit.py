"""Scoped gradient and conservation checks. Never open an operational archive."""
from dataclasses import replace
import json

import pytest
import torch

from training.revision_v21.relabel import fingerprint
from training.revision_v226.repair_fit import (
    LANES, _balanced, _fixture, _synthetic_parent, _synthetic_sample, audit, fit,
)


def test_audit_trains_each_declared_scope_without_promoting_or_seating():
    prior = torch.random.get_rng_state().clone()
    report = json.loads(json.dumps(audit(), allow_nan=False))
    assert torch.equal(prior, torch.random.get_rng_state())
    assert report["synthetic_only"] and not report["seating_authority"] and not report["promoted"]
    assert report["operational_fits"] == 0 and set(report["updates"]) == set(LANES)
    for arm, row in report["updates"].items():
        assert row["role"] == "repair_fit" and row["lane"] == LANES[arm]
        assert row["charged"] == len(row["sources"]) == 8
        assert 1 < row["parents"] < row["used"] < row["charged"]
        assert row["changed_parameters"] > 0 and not row["c1_ready"]
        if row["lane"] == "placement":
            assert row["counts"]["known"] == [6, 4, 0]
            assert row["counts"]["trainable"] == [True, True, False]
    assert report["updates"]["DYNAMICS"]["counts"]["exposures"] == 4
    assert report["updates"]["FORECAST"]["counts"]["cells_seen"] > 1
    assert report["updates"]["SCORE"]["changed_blocks"] == ["score"]
    assert report["updates"]["FIXTURE"]["changed_blocks"] == ["fixture", "score"]
    assert report["updates"]["EXTEND"]["changed_blocks"] == ["coeff", "extra"]
    assert report["updates"]["EXTEND"]["hand_export_status"] == "INSUFFICIENT"
    assert report["updates"]["EXTEND"]["hand_export"] is None


def test_siblings_share_one_parent_weight_and_missing_terms_are_masked():
    loss = torch.tensor([1., 1., 0., 99.], requires_grad=True)
    avg = _balanced(loss, torch.tensor([0, 0, 1, 2]), torch.tensor([True, True, True, False]))
    assert float(avg.detach()) == .5
    avg.backward()
    assert torch.equal(loss.grad, torch.tensor([.25, .25, .5, 0.]))


def test_locked_parent_frozen_reader_and_untrained_output_rows():
    parent = _synthetic_parent()
    seal = parent.identity()
    cohort = _fixture(parent, "placement")
    trained = fit("SCORE", parent, *cohort)
    assert parent.identity() == seal
    assert fingerprint(trained.module.reader) == fingerprint(parent.place.reader)
    assert fingerprint(trained.module.fixture) == fingerprint(parent.place.fixture)
    for key in ("weight", "bias"):
        assert torch.equal(getattr(trained.module.score.output[-1], key)[2],
                           getattr(parent.place.score.output[-1], key)[2])
    with pytest.raises(ValueError, match="extension"):
        trained.export_hand()
    extended = fit("EXTEND", parent, *cohort)
    with pytest.raises(ValueError, match="INSUFFICIENT"):
        extended.export_hand()
    assert fingerprint(extended.module.base) == fingerprint(parent.place)
    next(extended.module.extra.parameters()).zero_()
    with pytest.raises(ValueError, match="Changed"):
        extended.export_hand()
    with pytest.raises(ValueError, match="Wrong model"):
        fit("SCORE", _synthetic_parent(), *cohort)


def test_missing_contrast_does_not_produce_a_child():
    def unavailable(lane, i):
        return replace(_synthetic_sample(lane, i), opening=True, withdrawal=None, seating=None)

    parent = _synthetic_parent()
    cohort = _fixture(parent, "placement", sample_factory=unavailable)
    with pytest.raises(ValueError, match="No supported"):
        fit("EXTEND", parent, *cohort)


def test_frozen_prior_maps_effect_features_without_assuming_reader_coordinates():
    from training.revision_v22.forecast import RestrictedPrior
    from training.revision_v226.repair_fit import _forecast

    parent = _synthetic_parent()
    auth, book, rows = _fixture(parent, "pickup")
    x = rows[0].sample.prefix
    assert torch.equal(parent.coarse_prior(x), parent.prior(x)[:, 0])
    assert torch.equal(parent.coarse_prior(x), parent.coarse_prior(
        replace(x, pickup_key=x.pickup_key + 2., lift_summary=x.lift_summary + .2)))
    # An exact, constant categorical test prior isolates the input interpretation.
    parent.prior.network[-1].weight.zero_()
    parent.prior.network[-1].bias.copy_(torch.tensor([0., .5, -.5, .2]))
    observed = parent.coarse_prior(x)
    assert torch.equal(observed, parent.coarse_prior(replace(x, grip_prior=x.grip_prior + 100.)))
    assert torch.equal(observed[0], parent.prior.network[-1].bias.softmax(-1))
    _, loss, _ = _forecast(parent, [rows[0].sample, rows[1].sample], torch.tensor([0, 1]))
    target = torch.cat([parent.place.reader(*r.sample.arrival.triple()) for r in rows[:2]])
    labels = torch.cdist(target / parent.scale, parent.centers / parent.scale).argmin(-1)
    assert torch.allclose(loss(), -observed[0, labels].log().mean())
    with pytest.raises(ValueError, match="Wrong model"):
        fit("FORECAST", parent, auth, book, rows)
    wrong = RestrictedPrior(torch.ones((2, 2), dtype=torch.bool)).eval().requires_grad_(False)
    with pytest.raises(ValueError, match="prior"):
        replace(parent, prior=wrong).identity()


def test_no_masked_update_in_fixture_or_extension_coefficients():
    parent = _synthetic_parent()
    cohort = _fixture(parent, "placement")
    fixture = fit("FIXTURE", parent, *cohort)
    extension = fit("EXTEND", parent, *cohort)
    for name in ("weight", "bias"):
        assert torch.equal(getattr(fixture.module.score.output[-1], name)[2],
                           getattr(parent.place.score.output[-1], name)[2])
        coeff = getattr(extension.module.coeff[-1], name).reshape(3, -1)
        assert torch.count_nonzero(coeff[2]) == 0 and torch.count_nonzero(coeff[:2]) > 0
