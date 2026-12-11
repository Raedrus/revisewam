"""Evaluator-only ground-truth check for the right-side Fixture A terminal pose.

Call after the placement skill, withdrawal, and settlement. Do not provide the
returned state or verdict to the motion runner or to a model.
"""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class SeatGeometry:
    floor_z_m: float
    lower_xy_m: tuple[float, float]
    upper_xy_m: tuple[float, float]


# Match the visible collision hull authored in sim/rack_scene.py.
TAB_OUTLINE_M = np.array([
    (-.043, -.012), (.043, -.012), (.045, -.010), (.045, .005),
    (.038, .012), (-.043, .012), (-.045, .010), (-.045, -.010),
])
TAB_BOTTOM_M = np.column_stack((TAB_OUTLINE_M, np.full(len(TAB_OUTLINE_M), -.006)))
HEIGHT_TOL_M = .0015
MAX_HEIGHT_SPREAD_M = .0015
LATERAL_TOL_M = .0005
MAX_LINEAR_SPEED_M_S = .010
MAX_ANGULAR_SPEED_RAD_S = .20
MIN_WITHDRAWAL_Z_M = .090
MIN_OPEN_GAP_M = .045


def score_terminal(state, seat: SeatGeometry, *, tip_z_m: float, finger_gap_m: float) -> dict:
    """Score a settled PhysX root-link state against the collision seat envelope."""
    state = np.asarray(state, dtype=np.float64)
    if state.shape != (13,) or not np.isfinite(state).all() or not np.isclose(np.linalg.norm(state[3:7]), 1, atol=1e-4):
        raise ValueError("Expected finite world position, unit wxyz quaternion, and link velocities")
    rotation = Rotation.from_quat(state[[4, 5, 6, 3]])
    bottom = rotation.apply(TAB_BOTTOM_M) + state[:3]
    clearances = bottom[:, 2] - seat.floor_z_m
    low, high = float(clearances.min()), float(clearances.max())
    xy = bottom[:, :2]
    v = float(np.linalg.norm(state[7:10]))
    w = float(np.linalg.norm(state[10:]))
    footprint_fits = bool(np.all(xy >= np.asarray(seat.lower_xy_m) - LATERAL_TOL_M)
                          and np.all(xy <= np.asarray(seat.upper_xy_m) + LATERAL_TOL_M))
    oriented = bool(rotation.apply([1, 0, 0])[0] > 0)
    flush = low >= -HEIGHT_TOL_M and high <= HEIGHT_TOL_M and high - low <= MAX_HEIGHT_SPREAD_M
    checks = dict(footprint_fits=footprint_fits, keyed_end_correct=oriented, bottom_flush=flush,
                  stationary=v <= MAX_LINEAR_SPEED_M_S and w <= MAX_ANGULAR_SPEED_RAD_S,
                  gripper_clear=bool(tip_z_m >= MIN_WITHDRAWAL_Z_M and finger_gap_m >= MIN_OPEN_GAP_M))
    status = "seated" if all(checks.values()) else "failed"
    if status == "failed" and footprint_fits and oriented and checks["gripper_clear"] and high > HEIGHT_TOL_M:
        status = "partial_seat"
    return dict(success=all(checks.values()), status=status, checks=checks,
                max_bottom_clearance_mm=high * 1000, min_bottom_clearance_mm=low * 1000,
                bottom_height_spread_mm=(high-low) * 1000,
                bottom_corner_clearance_mm=(clearances*1000).tolist(),
                footprint_xy_bounds_m=np.stack([xy.min(0), xy.max(0)]).tolist(),
                root_link_state_w=state.tolist(), linear_speed_m_s=v, angular_speed_rad_s=w,
                tip_z_m=tip_z_m, finger_gap_m=finger_gap_m)
