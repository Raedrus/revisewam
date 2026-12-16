"""Paired measurements distinguish repeated drift from a response to changed support."""

import numpy as np
import pytest
from training.revision_v226_support import visibility as diag


def test_contrast_has_sign_and_keeps_zero():
    assert diag.contrast([0, 0, 2, 2])["agreement"] == 1.0
    assert diag.contrast([0, 2, 2, 0])["agreement"] == -1.0
    assert diag.contrast([7] * 4)["agreement"] == 0.0
    assert diag.contrast([[0, 0], [1, 0], [1, 0], [1, 1]])["agreement"] == 0.0
    with pytest.raises(ValueError):
        diag.contrast([0, 1, 2])


def test_error_compares_to_other_repeat():
    q = np.zeros((4, 4, 4))
    q[2], q[3] = 1.0, -1.0
    result = diag.crossed_error(q, q)
    assert result["opposite_repeat"] == 4 and result["command"] == 1
    assert diag.crossed_error(q, -q)["opposite_repeat"] == 0
    with pytest.raises(ValueError):
        diag.crossed_error(q, q[1:])


def test_no_repeats_are_no_evidence():
    assert diag.summarize([]) == dict(n=0, fields={}, crossed=None)
