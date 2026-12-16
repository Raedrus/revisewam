import json
import math

import numpy as np
import pytest

from training.revision_v226 import capacity_witness as c


def test_lower_bound_and_conditional_loss_thresholds():
    report = c.audit()
    json.dumps(report, allow_nan=False)
    witness = report["witness"]
    assert witness["checked"] and witness["count"] == 343
    assert witness["sha256"] == "be3fbb64b4e43fb1909911dca08edc4981172c686fca7c8796e9db9abfdc85bb"
    assert witness["exclusions"] == 1256
    assert witness["pairwise_checks"] == math.comb(witness["count"], 2)
    assert set(witness) == {"count", "sha256", "pairwise_checks", "exclusions", "exclusions_sha256", "checked"}
    assert report["after_prerequisites"] == {"lower": 287, "upper": 439}
    assert report["positions_reserved"] == 0 and report["discovery_probability"] is None
    assert not report["witnessed_count"]["feasible_at_zero_loss"]
    assert not report["witnessed_after_prerequisites"]["feasible_at_zero_loss"]
    for key, expected in (("unrestricted_ceiling", .036608769),
                          ("ceiling_after_prerequisites", .022026953)):
        study = report[key]
        low, high = study["maximum_loss_for_85"], study["first_excluded_loss"]
        assert low == pytest.approx(expected, abs=1e-9)
        assert 0 < high-low < 1.e-9
        assert study["at_5_percent_loss"]["joint_gain_only"] < .85
        # Re-evaluate both bracket endpoints independently using the original
        # binomial CDF and an exhaustive matrix of all affordable fixed splits.
        n = study["changed_budget"]
        for loss, qualifies in [(low, True), (high, False)]:
            powers = [np.array([0.] + [c.budget.gain_probability(i, k, loss=loss)
                                        for i in range(1, n+1)]) for k in (5, 1)]
            joint = np.outer(*powers)
            best = joint[np.indices(joint.shape).sum(0) <= n].max()
            assert bool(best >= .85) == qualifies


@pytest.mark.parametrize("points,seen,reason", [
    ([(0, 0, 0)], set(), "cylindrical"),
    ([(45000, 50000, 50000)], set(), "Recent"),
    ([(50001, 0, 0)], set(), "Outside"),
    ([(9000, 0, 0)], {(.9, 0., 0.)}, "Reused"),
    ([(9000, 0, 0), (22999, 0, 0)], set(), "Pairwise"),
])
def test_direct_witness_validation_denies_conflicts(points, seen, reason):
    with pytest.raises(ValueError, match=reason):
        c._verify(points, [[0, 0, 0]], [[45000, 50000, 50000]], seen)


def test_inclusive_exact_separation_and_strict_historical_radii():
    assert c._verify([(9000, 0, 0), (23000, 0, 0), (0, 0, -14000)],
                     [[0, 0, 0]], [[37000, 0, 0]], set())


def test_best_does_not_force_use_of_every_position():
    result = c._best([0., .9, .1, .3], [0., .5, .4, .2], 4)
    assert result["select_new"] == result["verify_new"] == 1
    assert result["joint_gain_only"] == pytest.approx(.45)
