"""The report is reconstructible without a learner, simulator or real observation."""

import numpy as np
import pytest
from handoff import check_v226_redesign as audit
from training.revision_v226_redesign import metrics, diagnostic, shadow, inspection


def test_disallow_weighting_repeated_layouts_as_independent():
    rng = np.random.default_rng(47)
    x = rng.normal(size=(7, 2, 4, 3, len(audit.NAMES), 4))
    y = rng.normal(size=(7, 4, 4))
    ens, _ = metrics.scores(x, y)
    parents = [1, 1, 1, 2, 3, 3, 4]
    p = metrics.panel(ens, list(range(7)), parents)
    e = (
        (x.mean(3) - y[:, None, :, None])
        .transpose(0, 1, 3, 2, 4)
        .reshape((7, 2, len(audit.NAMES), 16))
        .tolist()
    )
    audit.recover(p, e, parents)
    with pytest.raises(ValueError, match="Grip error"):
        audit.recover(p, e, [1, 2, 3, 4, 4, 4, 4])
    p["effects"]["balance"]["P"] += 1e-5
    with pytest.raises(ValueError, match="mixture"):
        audit.recover(p, e, parents)


def test_reject_substitution_of_other_command_for_same_grasp():
    d = []
    rng = np.random.default_rng(310)
    for i in range(2):
        left = rng.random((2, 7, len(audit.NAMES)))
        right = rng.random(left.shape)
        for j in (0, 13, 14):
            right[:, :, j] = left[:, :, j]
        d.append(
            dict(
                index=i,
                partner=1 - i,
                own=left.argmax(1).tolist(),
                alternate=right.argmax(1).tolist(),
                scores=left.tolist(),
                replaced=right.tolist(),
            )
        )
    valid = [dict(usable=True)] * 2
    bundle = dict(
        shadow=dict(execution=False, seat=False, comparisons=d, rates=shadow.ancillary(d, valid)),
        results=dict(results=dict(pairs=[dict(free=0, flat2=1)])),
        predictions=dict(entries=valid),
    )
    audit.shadow_check(bundle)
    d[0]["partner"] = 0
    with pytest.raises(ValueError, match="counterfactual"):
        audit.shadow_check(bundle)
    d[0]["partner"] = 1
    d[0]["own"][0][2] = (1 + d[0]["own"][0][2]) % 7
    with pytest.raises(ValueError, match="Wrong choice"):
        audit.shadow_check(bundle)


def test_agreement_checks_direction_and_size():
    a = np.asarray([1.0, 0.0, 2.0])
    assert diagnostic.agreement(a, a) == 1
    assert diagnostic.agreement(-a, a) == -1
    assert diagnostic.agreement(2 * a, a) == pytest.approx(0.8)
    assert diagnostic.agreement(0 * a, 0 * a) == 0


def test_html_payload_is_inert():
    assert "</script><script>" not in inspection.page({"caption": "</script><script>"})
    with pytest.raises(ValueError):
        inspection.page({"counter": np.nan})


def test_no_gain_on_the_shift_from_a_better_midpoint():
    from training.revision_v226_redesign.attribution import decompose

    # Both models predict a constant grip. A midpoint change helps overall MSE
    # without learning any difference between the two conditions.
    original = decompose([0.0], [-2.0], [2.0])
    midpoint = decompose([1.0], [-1.0], [2.0])
    perfect = decompose([0.0], [0.0], [2.0])
    for s in (original, midpoint, perfect):
        assert s["matched"] == s["midpoint"] + s["change"] / 4
        assert s["zero"] - s["change"] == s["alignment"] - s["magnitude"]
    assert original["matched"] > midpoint["matched"]
    assert original["change"] == midpoint["change"] == 4.0
    assert perfect["change"] == perfect["matched"] == 0.0


def test_saved_camera_schedule_and_separate_duplicate_detection():
    from training.revision_v226_redesign.framecheck import schedule, repeats

    expected = [0, 3, 4, 6, 7]
    assert schedule(expected, 7, {"start": 0, "lift": 4, "arrival": 7}) == (expected, True)
    assert schedule([0, 3, 6, 7], 7, {"lift": 4, "arrival": 7}) == (expected, False)
    crops = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 1, 1, 3)
    crops[2, 0] = crops[1, 0]
    crops[3] = crops[0]
    assert repeats(crops) == ([[0, 3]], [[2], [], [], []])
