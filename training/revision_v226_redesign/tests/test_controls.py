import numpy as np
import pytest
from training.revision_v226_redesign import response, metrics, shadow, port, protocol, codec
from training.revision_v226_transfer.reader import VISION


def test_station_score_arg_permutation():
    rng = np.random.default_rng(14)
    d = [(lambda x: np.ones((1, 4)), rng.normal(size=(25, 2))) for _ in range(4)]
    codes = rng.normal(size=(2, 7, 4, 3, 18, 4))
    v = bytes(response.FRAME)
    p = response.score(d, v, codes)
    perm = [6, 2, 4, 1, 0, 3, 5]
    np.testing.assert_allclose(p[:, perm], response.score(d, v, codes[:, perm]), rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        response.score(d, v + b"0000", codes)


def test_command_only_cannot_use_scene():
    decisions = [dict(own=[[0] * 18 for _ in range(2)], alternate=[[0] * 18 for _ in range(2)])]
    shadow.ancillary(decisions, [dict(usable=True)])
    decisions[0]["alternate"][1][0] = 1
    with pytest.raises(ValueError):
        shadow.ancillary(decisions, [dict(usable=True)])


def test_no_bias_from_frozen_mean_or_arm_axes():
    x = np.zeros((2, 4, 3, 13, 4))
    y = np.arange(32).reshape(2, 4, 4)
    p = np.zeros((4, 3, 4, 4))
    z = metrics.append_controls(x, y, p)
    assert z.shape == (2, 4, 3, len(metrics.NAMES), 4)
    for k in range(3):
        np.testing.assert_array_equal(z[:, :, k, 13], y)
    assert not z[:, :, :, 14:].any()
