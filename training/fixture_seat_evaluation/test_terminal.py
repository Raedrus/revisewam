"""Regression checks for the ground-truth terminal scoring rule."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .terminal import SeatGeometry, score_terminal


SEAT = SeatGeometry(.009, (.293, .101), (.387, .129))


def state(*, position=(.340, .115, .015), pitch_degrees=0., yaw_degrees=0.,
          linear_velocity=(0., 0., 0.)):
    q_xyzw = Rotation.from_euler("yz", [pitch_degrees, yaw_degrees], degrees=True).as_quat()
    return np.r_[position, q_xyzw[[3, 0, 1, 2]], linear_velocity, [0., 0., 0.]]


def score(pose, jaw=.080, tool_z=.110):
    return score_terminal(pose, SEAT, tip_z_m=tool_z, finger_gap_m=jaw)


def test_flush_stationary_tab_passes():
    verdict = score(state())
    assert verdict["success"] and verdict["status"] == "seated"
    assert verdict["max_bottom_clearance_mm"] == pytest.approx(0)


def test_released_but_perched_tab_fails():
    verdict = score(state(position=(.340, .115, .0174), pitch_degrees=3))
    assert not verdict["success"] and verdict["status"] == "partial_seat"
    assert verdict["checks"]["gripper_clear"] and not verdict["checks"]["bottom_flush"]
    assert verdict["bottom_height_spread_mm"] > 4


@pytest.mark.parametrize(("pose", "jaw", "check"), (
    (state(position=(.350, .115, .015)), .080, "footprint_fits"),
    (state(position=(.340, .120, .015)), .080, "footprint_fits"),
    (state(yaw_degrees=180), .080, "keyed_end_correct"),
    (state(linear_velocity=(.02, 0., 0.)), .080, "stationary"),
    (state(), .023, "gripper_clear"),
))
def test_other_failure_modes(pose, jaw, check):
    verdict = score(pose, jaw=jaw)
    assert not verdict["success"] and not verdict["checks"][check]
