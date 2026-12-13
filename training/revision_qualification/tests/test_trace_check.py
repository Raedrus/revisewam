"""Synthetic encoder scripts only. No simulator, episodes or saved actions."""
import json

import numpy as np
import pytest

from training import rack_skills as skills
from training.revision_qualification.trace_check import verify_trace


def _pose(z, x=.45, jaw=.01):
    q = np.array([0, -.4, 0, -2.3, 0, 1.9, .785, jaw, jaw], np.float32)
    for _ in range(35):
        q = skills.ik_step(q, [x, 0, z], 0, jaw)
    return q


def _record(samples):
    trace = dict(nest_xy=[.44, 0], rack_axis=[2., 0], grasp_mm=10.)
    actions = []
    history = [samples[0]]

    def step(action):
        actions.append(action)
        history.append(samples[min(len(actions), len(samples) - 1)])

    result = skills.execute_place(lambda: (None, None, history[-1]), step, **trace)
    trace.update({k: v for k, v in result.items() if not k.endswith("_obs")})
    return trace, np.asarray(history), np.asarray(actions)


def test_release_and_withdraw():
    data = _record([_pose(.07)] + [_pose(.019)] * 23 + [_pose(.115, jaw=.04)])
    out = verify_trace(*data)
    json.dumps(out, allow_nan=False)
    assert out["stop_type"] == "target_reached" and out["released"]
    assert out["descent_commands"] == out["withdrawal_commands"] == 1
    assert out["opening_commands"] == 22 and out["withdrawal_reached"]
    assert out["final_gap_mm"] == pytest.approx(80)


@pytest.mark.parametrize("x,z,stop,n", [
    (.45, .035, "vertical_stall", 21),
    (.46, .035, "xy_deflection", 15),
    (.45, .07, "step_limit", 180),
])
def test_rebound(x, z, stop, n):
    out = verify_trace(*_record([_pose(.022), _pose(z, x)]))
    assert out["stop_type"] == stop and out["descent_commands"] == n
    assert out["true_min_tip_z_mm"] == pytest.approx(22, abs=.001)
    assert out["decision_z_mm"] == pytest.approx(z * 1000, abs=.001)
    assert out["jammed"] and out["z_failed"] and out["xy_failed"] == (x == .46)
    assert out["hold_commands"] == 10 and out["withdrawal_commands"] == 95
    assert not out["withdrawal_reached"]


def test_gap_and_tamper():
    trace, q, a = _record([_pose(.019, jaw=.002)])
    out = verify_trace(trace, q, a)
    assert out["gap_failed"] and not out["released"] and not out["stalled"]
    for key in ("released", "stalled", "jammed", "gap_at_lowest_m", "min_tip_z_m", "xy_deflect_m"):
        with pytest.raises(ValueError, match=key):
            verify_trace({**trace, key: not trace[key] if isinstance(trace[key], bool)
                          else trace[key] + .001}, q, a)
    for sensors, actions in [(q[:-1], a[:-1]), (q, a[:-1]),
                             (np.vstack([q, q[-1]]), np.vstack([a, a[-1]]))]:
        with pytest.raises(ValueError):
            verify_trace(trace, sensors, actions)
    a[-1, 0] += .001
    with pytest.raises(ValueError, match="Command mismatch"):
        verify_trace(trace, q, a)
