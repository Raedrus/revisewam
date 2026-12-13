"""Offline PLACE verification. Only the recorded joint sensors advance on step."""
from __future__ import annotations

from numbers import Real

import numpy as np

from training import rack_skills as skills


COMMAND_ATOL = 1e-7
METRIC_ATOL_M = 1e-9


def _scalar(trace, key):
    x = trace.get(key)
    if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x):
        raise ValueError(f"Invalid scalar {key}")
    return float(x)


def _decision(history, target):
    """Reconstruct the first stopping condition from measured tip positions."""
    low = np.inf
    slow = off = 0
    previous_z = None
    for i, q in enumerate(history[:181]):
        tip = skills.tip_pose(q)[0]
        z = float(tip[2])
        low = min(low, z)
        error = float(np.linalg.norm(tip[:2] - target))
        # Sample 180 is measured after the last command, outside the loop.
        if i == 180:
            reason = "step_limit"
        elif z <= .020 and error <= .003:
            reason = "target_reached"
        else:
            if i >= 12 and z < .052:
                slow = slow + 1 if z > .024 and previous_z - z < .00018 else 0
                off = off + 1 if error > .0045 else 0
            previous_z = z
            if slow < 10 and off < 4:
                continue
            if slow >= 10:
                reason = "vertical_stall_and_xy_deflection" if off >= 4 else "vertical_stall"
            else:
                reason = "xy_deflection"
        return i, reason, low, tip, error, skills.finger_gap_m(q)
    raise ValueError("Trace ended during descent")


def verify_trace(trace: dict, joint_history: np.ndarray, commands: np.ndarray) -> dict:
    """Raise ValueError on inconsistent evidence. Release describes a controller decision."""
    history = np.asarray(joint_history)
    commands = np.asarray(commands)
    if (commands.ndim != 2 or commands.shape[1] != 9
            or history.shape != (len(commands) + 1, 9)
            or not np.issubdtype(commands.dtype, np.floating)
            or not np.issubdtype(history.dtype, np.floating)
            or not np.isfinite(history).all() or not np.isfinite(commands).all()):
        raise ValueError("Expected finite floating [T+1,9] sensors and [T,9] commands")
    nest = np.asarray(trace.get("nest_xy"), dtype=float)
    axis = np.asarray(trace.get("rack_axis"), dtype=float)
    grasp = _scalar(trace, "grasp_mm")
    if (nest.shape != (2,) or axis.shape != (2,) or not np.isfinite(nest).all()
            or not 0 < np.linalg.norm(axis) < np.inf):
        raise ValueError("Invalid nest_xy or rack_axis")
    target = nest + (grasp / 1000) * (axis / np.linalg.norm(axis))
    n, stop, low, tip, error, gap = _decision(history, target)
    z = float(tip[2])
    failures = dict(z_failed=z > .024, xy_failed=error > .0045, gap_failed=gap < .016)
    released = not any(failures.values())
    flags = dict(released=released, jammed=not released,
                 stalled=stop not in ("target_reached", "step_limit"))

    cursor = 0
    max_error = 0.

    def observe():
        return cursor, None, history[cursor]  # Unused image slot tags the sample index.

    def step(action):
        nonlocal cursor, max_error
        if cursor >= len(commands):
            raise ValueError(f"Missing command {cursor}")
        delta = float(np.max(np.abs(action.astype(float) - commands[cursor])))
        if not delta <= COMMAND_ATOL:
            raise ValueError(f"Command mismatch at {cursor}, max absolute error {delta}")
        max_error = max(max_error, delta)
        cursor += 1

    result = skills.execute_place(observe, step, nest, axis, grasp)
    if cursor != len(commands):
        raise ValueError("Trailing commands after PLACE")
    if result["lowest_obs"][0] != n:
        raise ValueError("Descent boundary mismatch")
    for key, value in flags.items():
        if trace.get(key) is not value or result[key] != value:
            raise ValueError(f"Flag mismatch for {key}")
    # The routine's min_tip_z_m names the decision sample, even on a rebound.
    for key, value in dict(min_tip_z_m=z, xy_deflect_m=error, gap_at_lowest_m=gap).items():
        if not (abs(_scalar(trace, key) - value) <= METRIC_ATOL_M
                and abs(result[key] - value) <= METRIC_ATOL_M):
            raise ValueError(f"Metric mismatch for {key}")

    opening, hold = (22, 0) if released else (0, 10)
    start = n + opening + hold
    goal = np.r_[target if released else tip[:2], .115]
    distances = [float(np.linalg.norm(skills.tip_pose(q)[0] - goal)) for q in history[start:]]
    withdrawal = next((i for i, d in enumerate(distances) if d <= .005), 95)
    if start + withdrawal != cursor:
        raise ValueError("Withdrawal length mismatch")
    return dict(stop_type=stop, descent_commands=n, true_min_tip_z_mm=low * 1000,
                decision_z_mm=z * 1000, decision_xy_error_mm=error * 1000,
                decision_gap_mm=gap * 1000, **failures, **flags,
                opening_commands=opening, hold_commands=hold, withdrawal_commands=withdrawal,
                withdrawal_target_xyz_mm=(goal * 1000).tolist(),
                withdrawal_final_error_mm=distances[-1] * 1000,
                withdrawal_reached=distances[-1] <= .005,
                final_gap_mm=skills.finger_gap_m(history[-1]) * 1000,
                total_commands=cursor, max_command_abs_error=max_error)
