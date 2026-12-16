"""Test the portable readout against synthetic evidence, including false success reports."""

from copy import deepcopy
from itertools import product

import pytest
from handoff import check_v23
from training.revision_v23.observe import consequence


def test_endpoint_truth_table():
    for status, opened, cleared in product(
        ("withdrawn", "abort_withdrawal", "sensor_fault", "interrupted", "missing"),
        (True, False, None),
        (True, False, None),
    ):
        t = dict(
            status=status,
            opening=opened,
            withdrawal=cleared,
            events={"O": dict(value=opened), "W": dict(value=cleared)},
        )
        assert check_v23.endpoint(t) is consequence(status, opened, cleared)
    t.update(status="withdrawn", opening=True)
    with pytest.raises(ValueError, match="Sensor substitution"):
        check_v23.endpoint(t)


def test_counter_cannot_erase_clear_miss_or_unknown():
    row = dict(layout="east", goal=[0, 13], mode="open", ordinal=0)
    obs = [dict(clear=True, rgb="s"), dict(clear=None, rgb="u")]
    records = [
        dict(scored=True, success=False, reason="perch"),
        dict(scored=False, success=None, reason="interrupted"),
    ]
    total = dict(
        seats=0,
        assigned=2,
        withdrawn=1,
        unknown=1,
        raw_false_seats=[0],
        raw_missed_seats=[],
        uncalled_seats=[],
        clear_without_seat=[0],
        seat_without_clear=[],
        reasons={"perch": 1, "interrupted": 1},
    )
    audit = dict(
        records=records, total=total, by={k: {str(v): deepcopy(total)} for k, v in row.items()}
    )
    check_v23.check_scores([row, row], obs, audit)
    for field, value in (
        ("raw_false_seats", []),
        ("clear_without_seat", []),
        ("unknown", 0),
        ("assigned", 1),
        ("seats", 1),
    ):
        altered = deepcopy(audit)
        altered["by"]["layout"]["east"][field] = value
        with pytest.raises(ValueError):
            check_v23.check_scores([row, row], obs, altered)


def test_wrist_audit_keeps_unreadable_views_unknown():
    import numpy as np
    from training.revision_v23.handoff_audit import fit
    from training.revision_v2.handoff import centre

    q = np.zeros(9, dtype=np.float32)
    for w, x, reason in [(0, 40, "no_contour"), (3, 40, "small_area"), (90, 0, "touches_frame")]:
        rgb = np.zeros((960, 1280, 3), dtype=np.uint8)
        rgb[200:241, x : x + w] = (255, 136, 0)
        assert centre(rgb, q) is None
        assert fit(rgb, q)[0] == reason


def test_camera_ablation_keeps_missing_images_out_of_mae():
    from training.revision_v23.pitch_check import summary

    row = dict(actual_span=-29.0, measured_pitch=-28.0, flat=-12.0, opposite=11.0)
    result = summary([dict(measurement=row), dict(measurement=None)])
    assert result["n"] == 1 and result["assigned"] == 2
    assert result["measured_pitch"]["below"] == 1 and result["flat"]["below"] == 0
    assert result["measured_pitch"]["mae_mm"] == 1
    assert result["opposite"]["above"] == 1
