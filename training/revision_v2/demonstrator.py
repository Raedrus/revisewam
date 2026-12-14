"""Teacher only. 42667e1 breakaway with a versioned height argument."""
import numpy as np

from training.rack_skills import (
    JAW_CLOSED_M, JAW_OPEN_M, _move_tip, finger_gap_m, ik_step, tip_pose,
)


def demonstrate_grasp(observe, step, tab_xyz, tab_axis, offset_mm, stroke_mm, jaw_mm, z_mm=13.):
    axis = tab_axis / np.linalg.norm(tab_axis)
    xy = tab_xyz[:2] + offset_mm * axis / 1000
    yaw = np.arctan2(axis[1], axis[0])
    pickup = np.r_[xy, z_mm/1000.]
    _move_tip(observe, step, np.r_[xy, .110], yaw, JAW_OPEN_M,
              ticks=110, max_dq=.085, tol_xyz=.0025, tol_yaw_rad=.03)
    _move_tip(observe, step, pickup, yaw, JAW_OPEN_M,
              ticks=70, max_dq=.060, tol_xyz=.0015, tol_yaw_rad=.03)
    obs = observe()
    jaw_light = jaw_mm / 1000
    for jaw in np.linspace(JAW_OPEN_M, jaw_light, 18):
        step(ik_step(obs[2], pickup, yaw, jaw, max_dq=.030))
        obs = observe()
    light_close = _move_tip(observe, step, pickup, yaw, jaw_light, ticks=15, max_dq=.03)["obs"]
    obs = light_close
    start_tip = tip_pose(obs[2])[0]
    slide = np.r_[-stroke_mm * axis / 1000, 0.]
    for fraction in np.linspace(0, 1, 37)[1:]:
        step(ik_step(obs[2], start_tip + fraction * slide, yaw, jaw_light, max_dq=.025))
        obs = observe()
    end_goal = start_tip + slide
    stroke_end = _move_tip(observe, step, end_goal, yaw, jaw_light, ticks=24,
                           max_dq=.025, tol_xyz=.0009, tol_yaw_rad=.03)["obs"]
    end_tip = tip_pose(stroke_end[2])[0]
    clamped = _move_tip(observe, step, end_goal, yaw, JAW_CLOSED_M, ticks=24, max_dq=.030)["obs"]
    lift = _move_tip(observe, step, np.r_[end_goal[:2], .145], yaw, JAW_CLOSED_M,
                     ticks=75, max_dq=.075, tol_xyz=.003)["obs"]
    height = tip_pose(lift[2])[0][2]
    gap = finger_gap_m(lift[2])
    return dict(
        lifted=bool(.018 <= gap <= .030 and height >= .110),
        obs=lift,
        light_close=light_close,
        stroke_end=stroke_end,
        clamped=clamped,
        measured_stroke_mm=-1000 * float((end_tip - start_tip)[:2] @ axis),
        lift_gap_mm=1000 * gap,
        close_gap_mm=1000 * finger_gap_m(light_close[2]),
        stroke_gap_mm=1000 * finger_gap_m(stroke_end[2]),
    )

def teacher(trace,cmd):
    """Fresh teleoperation substitute on permitted training draws only."""
    from training.rack_skills import localize_rack_scene, execute_carry, execute_place
    from importlib.util import spec_from_file_location, module_from_spec
    from .contracts import ROOT
    spec=spec_from_file_location("teacher_measure",ROOT/"outputs/mini-pilot-v2/held_offset.py")
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    loc=localize_rack_scene(*trace.views,trace.q[-1])
    trace.goal=cmd
    trace.local=loc
    trace.intent()
    grasp=demonstrate_grasp(trace.sense,trace.step,loc["tab_xyz"],loc["tab_axis"],cmd.x,28.,10.7,cmd.z)
    trace.boundary("lift")
    if not grasp["lifted"]:
        return "lift_failed"
    try:
        corr=mod.held_offset((None,trace.views[1],trace.q[-1]))
    except ValueError:
        return "correction_failed"
    trace.info["teacher_offset_mm"]=float(corr)
    args=(trace.sense,trace.step,loc["nest_xy"],loc["rack_axis"],corr)
    trace.stage=1
    result=execute_carry(*args)
    trace.boundary("arrival")
    if not result["arrived"]:
        return "arrival_failed"
    trace.stage=2
    result=execute_place(*args)
    trace.info.update(open_commanded=bool(result["released"]),stalled=bool(result["stalled"]))
    trace.boundary("withdrawal")
    return "withdrawn"

