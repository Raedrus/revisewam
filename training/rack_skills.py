"""Sensor-only parameterized skills (GRASP, CARRY, PLACE) for RackScene."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, pi
from typing import Callable, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from sim.workspace_mount import WORKSPACE_MOUNTS
from sim.wrist_mount import DEFAULT_WRIST, GRASP_CENTER_HAND_M, WRIST_MOUNTS

PANDA_ORIGINS = np.array(
    (
        (0.0, 0.0, 0.333),
        (0.0, 0.0, 0.0),
        (0.0, -0.316, 0.0),
        (0.0825, 0.0, 0.0),
        (-0.0825, 0.384, 0.0),
        (0.0, 0.0, 0.0),
        (0.088, 0.0, 0.0),
    ),
    dtype=np.float64,
)
PANDA_ROTATIONS = Rotation.from_euler(
    "x", np.pi / 2.0 * np.array((0.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0))
).as_matrix()
HAND_ROTATION = Rotation.from_euler("z", -np.pi / 4.0).as_matrix()
TOP_DOWN = np.diag((1.0, -1.0, -1.0))
TIP_OFFSET = np.array(GRASP_CENTER_HAND_M, dtype=np.float64)

Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973], dtype=np.float64)
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973], dtype=np.float64)
JAW_OPEN_M = 0.040
JAW_CLOSED_M = 0.002


@dataclass
class PinholeCam:
    """Calibrated pinhole camera in world coordinates with ROS optical axes."""

    eye: np.ndarray
    R: np.ndarray
    K: np.ndarray
    width: int
    height: int

    def project(self, world_xyz: np.ndarray) -> np.ndarray:
        cam_pt = (np.asarray(world_xyz, dtype=np.float64) - self.eye) @ self.R
        uvw = cam_pt @ self.K.T
        return uvw[:2] / uvw[2]

    def on_plane(self, uv: np.ndarray, z_plane: float) -> np.ndarray:
        ray = (np.r_[uv, 1.0] @ np.linalg.inv(self.K).T) @ self.R.T
        t = (z_plane - self.eye[2]) / ray[2]
        return self.eye + t * ray


def hand_kinematics(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Panda hand position, orientation matrix, and 6x7 geometric Jacobian."""
    q = np.asarray(q, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)
    pos = np.zeros(3, dtype=np.float64)
    axes, pivots = [], []
    turns = Rotation.from_euler("z", q[:7]).as_matrix()
    for disp, origin_rot, turn in zip(PANDA_ORIGINS, PANDA_ROTATIONS, turns):
        pos = pos + rot @ disp
        rot = rot @ origin_rot
        axes.append(rot[:, 2])
        pivots.append(pos)
        rot = rot @ turn
    pos = pos + rot @ np.array([0.0, 0.0, 0.107], dtype=np.float64)
    pivots_arr = np.stack(pivots)
    axes_arr = np.stack(axes)
    jac = np.concatenate((np.cross(axes_arr, pos - pivots_arr).T, axes_arr.T), axis=0)
    return pos, rot @ HAND_ROTATION, jac


def tip_pose(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return fingertip midpoint XYZ, hand rotation, and current hand yaw (rad)."""
    hand_pos, hand_rot, _ = hand_kinematics(q)
    tip_xyz = hand_pos + hand_rot @ TIP_OFFSET
    yaw = float(atan2(hand_rot[1, 0], hand_rot[0, 0]))
    return tip_xyz, hand_rot, yaw


def finger_gap_m(q: np.ndarray) -> float:
    """Return total measured gripper gap (metres) from joint encoders."""
    return float(q[7] + q[8])


def ik_step(
    q: np.ndarray,
    target_tip_xyz: np.ndarray,
    target_yaw_rad: float,
    jaw_m: float,
    max_dq: float = 0.055,
    damping: float = 0.03,
) -> np.ndarray:
    """Compute one bounded 9-DoF joint target moving fingertip midpoint toward target."""
    q = np.asarray(q, dtype=np.float64)
    r_des = Rotation.from_euler("z", target_yaw_rad).as_matrix() @ TOP_DOWN
    target_hand = np.asarray(target_tip_xyz, dtype=np.float64) - r_des @ TIP_OFFSET
    pos, rot, jac = hand_kinematics(q)
    err = np.r_[target_hand - pos, Rotation.from_matrix(r_des @ rot.T).as_rotvec()]
    dq = jac.T @ np.linalg.solve(jac @ jac.T + (damping**2) * np.eye(6), err)
    scale = min(1.0, max_dq / max(float(np.abs(dq).max()), 1e-8))
    q_next = np.clip(q[:7] + dq * scale, Q_MIN, Q_MAX)
    jaw = float(np.clip(jaw_m, 0.0, JAW_OPEN_M))
    return np.r_[q_next, jaw, jaw].astype(np.float32)


def workspace_camera(width: int, height: int, profile: str = "front_high_72") -> PinholeCam:
    """Construct calibrated workspace pinhole camera from mount specification."""
    eye, target = (np.array(v, dtype=np.float64) for v in WORKSPACE_MOUNTS[profile])
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    r_mat = np.stack((right, down, fwd), axis=1)
    fx = width * 29.0 / 36.0
    k_mat = np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]])
    return PinholeCam(eye=eye, R=r_mat, K=k_mat, width=width, height=height)


def wrist_camera(ws_cam: PinholeCam, q: np.ndarray, wrist_profile: str = DEFAULT_WRIST) -> PinholeCam:
    """Construct calibrated wrist pinhole camera from hand forward kinematics."""
    off, quat = WRIST_MOUNTS[wrist_profile]
    hand_pos, hand_rot, _ = hand_kinematics(q)
    eye = hand_pos + hand_rot @ np.array(off, dtype=np.float64)
    r_w = hand_rot @ Rotation.from_quat(np.array(quat)[[1, 2, 3, 0]]).as_matrix()
    k_w = ws_cam.K.copy()
    k_w[0, 0] *= 19.0 / 29.0
    k_w[1, 1] *= 19.0 / 29.0
    return PinholeCam(eye=eye, R=r_w, K=k_w, width=ws_cam.width, height=ws_cam.height)


def _triangulate(cam_a: PinholeCam, uv_a: np.ndarray, cam_b: PinholeCam, uv_b: np.ndarray) -> Tuple[np.ndarray, float]:
    ray_a = (np.r_[uv_a, 1.0] @ np.linalg.inv(cam_a.K).T) @ cam_a.R.T
    ray_b = (np.r_[uv_b, 1.0] @ np.linalg.inv(cam_b.K).T) @ cam_b.R.T
    ray_a /= np.linalg.norm(ray_a)
    ray_b /= np.linalg.norm(ray_b)
    s, t = np.linalg.lstsq(np.stack([ray_a, -ray_b], axis=1), cam_b.eye - cam_a.eye, rcond=None)[0]
    p_a, p_b = cam_a.eye + ray_a * s, cam_b.eye + ray_b * t
    return 0.5 * (p_a + p_b), float(np.linalg.norm(p_a - p_b))


def _largest_contour(
    rgb: np.ndarray,
    hsv_low: Tuple[int, int, int],
    hsv_high: Tuple[int, int, int],
    name: str,
    approx: int,
) -> np.ndarray:
    """Return the largest external HSV contour or raise if missing/too small."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, hsv_low, hsv_high)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, approx)
    if not contours:
        raise ValueError(f"No visible {name} contour")
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 80:
        raise ValueError(f"Insufficient visible {name} area")
    return contour


def _largest_box(rgb: np.ndarray, hsv_low: Tuple[int, int, int], hsv_high: Tuple[int, int, int], name: str):
    contour = _largest_contour(rgb, hsv_low, hsv_high, name, cv2.CHAIN_APPROX_SIMPLE)
    rect = cv2.minAreaRect(contour)
    return np.array(rect[0], dtype=np.float64), cv2.boxPoints(rect).astype(np.float64)


def _world_box(
    cam: PinholeCam,
    rgb: np.ndarray,
    hsv_low: Tuple[int, int, int],
    hsv_high: Tuple[int, int, int],
    z_plane: float,
    name: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project HSV contour points onto world z_plane before fitting a rectangle in mm."""
    contour = _largest_contour(rgb, hsv_low, hsv_high, name, cv2.CHAIN_APPROX_NONE)
    cnt = contour.reshape(-1, 2).astype(np.float64)
    rays = (np.column_stack([cnt, np.ones(len(cnt))]) @ np.linalg.inv(cam.K).T) @ cam.R.T
    t = (z_plane - cam.eye[2]) / rays[:, 2]
    wxy = cam.eye[:2] + t[:, None] * rays[:, :2]
    rect = cv2.minAreaRect((wxy * 1000.0).astype(np.float32))
    box_mm = cv2.boxPoints(rect).astype(np.float64)
    edges = np.roll(box_mm, -1, axis=0) - box_mm
    axis = edges[int(np.linalg.norm(edges, axis=1).argmax())]
    axis = axis / np.linalg.norm(axis)
    if axis[0] < 0.0:
        axis = -axis
    center_xy = box_mm.mean(axis=0) / 1000.0
    return center_xy, axis


def localize_rack_scene(
    ws_rgb: np.ndarray,
    wr_rgb: np.ndarray,
    q: np.ndarray,
    *,
    workspace_profile: str = "front_high_72",
    wrist_profile: str = DEFAULT_WRIST,
) -> dict:
    """Estimate tab pose/axis and symmetric steel rack nest center/axis from RGB + joints only."""
    h, w = ws_rgb.shape[:2]
    ws_cam = workspace_camera(w, h, workspace_profile)
    wr_cam = wrist_camera(ws_cam, q, wrist_profile)

    tab_ws_uv, _ = _largest_box(ws_rgb, (12, 60, 85), (20, 255, 255), "tab_ws")
    tab_wr_uv, _ = _largest_box(wr_rgb, (12, 60, 85), (20, 255, 255), "tab_wrist")
    tab_xyz, mismatch = _triangulate(ws_cam, tab_ws_uv, wr_cam, tab_wr_uv)
    if mismatch > 0.015 or not np.isfinite(tab_xyz).all():
        raise ValueError(f"Inconsistent stereo tab triangulation (mismatch={mismatch:.4f}m)")
    _, tab_axis = _world_box(ws_cam, ws_rgb, (12, 60, 85), (20, 255, 255), float(tab_xyz[2]), "tab_ws")

    # Project steel-body contour (excluding brass lip) onto z=0.005m before fitting rectangle.
    nest_xy, rack_axis = _world_box(ws_cam, ws_rgb, (85, 25, 30), (125, 180, 220), 0.005, "rack_body")
    return dict(
        tab_xyz=tab_xyz,
        tab_axis=tab_axis,
        nest_xy=nest_xy,
        rack_axis=rack_axis,
        stereo_mismatch_m=mismatch,
    )


def _wrap_angle(delta: float) -> float:
    return float((delta + pi) % (2.0 * pi) - pi)


def _move_tip(
    observe: Callable[[], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    step: Callable[[np.ndarray], None],
    target_tip_xyz: np.ndarray,
    target_yaw_rad: float,
    jaw_m: float,
    ticks: int,
    *,
    max_dq: float = 0.08,
    tol_xyz: float | None = None,
    tol_yaw_rad: float | None = None,
    stall_ticks: int | None = None,
    stall_eps: float = 0.00025,
    min_stall_step: int = 18,
) -> dict:
    """Servo tip toward fixed target over up to `ticks` control steps."""
    target_tip = np.asarray(target_tip_xyz, dtype=np.float64)
    prev_tip = None
    stall_count = 0
    obs = observe()
    for t in range(ticks):
        ws, wr, q = obs
        cur_tip, _, cur_yaw = tip_pose(q)
        pos_ok = tol_xyz is not None and float(np.linalg.norm(cur_tip - target_tip)) <= tol_xyz
        yaw_ok = tol_yaw_rad is None or abs(_wrap_angle(target_yaw_rad - cur_yaw)) <= tol_yaw_rad
        if pos_ok and yaw_ok:
            return dict(obs=obs, ticks=t, stalled=False)
        if stall_ticks is not None and prev_tip is not None and t >= min_stall_step:
            if float(np.linalg.norm(cur_tip - prev_tip)) < stall_eps:
                stall_count += 1
                if stall_count >= stall_ticks:
                    return dict(obs=obs, ticks=t, stalled=True)
            else:
                stall_count = 0
        prev_tip = cur_tip
        cmd = ik_step(q, target_tip, target_yaw_rad, jaw_m, max_dq=max_dq)
        step(cmd)
        obs = observe()
    return dict(obs=obs, ticks=ticks, stalled=False)


def execute_grasp(
    observe: Callable[[], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    step: Callable[[np.ndarray], None],
    tab_xyz: np.ndarray,
    tab_axis: np.ndarray,
    grasp_mm: float,
) -> dict:
    """Approach, descend, close on the tab at grasp_mm, and lift vertically."""
    axis = np.asarray(tab_axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    pick_xy = np.asarray(tab_xyz[:2], dtype=np.float64) + (grasp_mm / 1000.0) * axis
    yaw = float(atan2(axis[1], axis[0]))

    # 1. Pre-grasp hover above pickup point (converge XY, Z, and wrist yaw).
    _move_tip(
        observe, step, np.r_[pick_xy, 0.110], yaw, JAW_OPEN_M,
        ticks=110, max_dq=0.085, tol_xyz=0.0025, tol_yaw_rad=0.03,
    )
    # 2. Vertical descent to grip height.
    _move_tip(
        observe, step, np.r_[pick_xy, 0.013], yaw, JAW_OPEN_M,
        ticks=70, max_dq=0.060, tol_xyz=0.0015, tol_yaw_rad=0.03,
    )
    # 3. Smooth finger closure + hold.
    obs = observe()
    for t in range(18):
        jaw = JAW_OPEN_M + (JAW_CLOSED_M - JAW_OPEN_M) * ((t + 1) / 18.0)
        step(ik_step(obs[2], np.r_[pick_xy, 0.013], yaw, jaw, max_dq=0.030))
        obs = observe()
    _move_tip(observe, step, np.r_[pick_xy, 0.013], yaw, JAW_CLOSED_M, ticks=12, max_dq=0.030)
    # 4. Vertical lift to transit altitude.
    res = _move_tip(
        observe, step, np.r_[pick_xy, 0.145], yaw, JAW_CLOSED_M,
        ticks=75, max_dq=0.075, tol_xyz=0.003,
    )
    ws, wr, q = res["obs"]
    cur_tip, _, _ = tip_pose(q)
    gap = finger_gap_m(q)
    lifted = bool(0.018 <= gap <= 0.030 and cur_tip[2] >= 0.110)
    return dict(lifted=lifted, gap_m=gap, tip_xyz=cur_tip.tolist(), obs=(ws, wr, q))


def execute_carry(
    observe: Callable[[], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    step: Callable[[np.ndarray], None],
    nest_xy: np.ndarray,
    rack_axis: np.ndarray,
    grasp_mm: float,
) -> dict:
    """Carry held tab smoothly across workspace and descend to pre-place hover above nest."""
    axis = np.asarray(rack_axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    place_xy = np.asarray(nest_xy, dtype=np.float64) + (grasp_mm / 1000.0) * axis
    rack_yaw = float(atan2(axis[1], axis[0]))

    obs = observe()
    start_tip, _, start_yaw = tip_pose(obs[2])
    dyaw = _wrap_angle(rack_yaw - start_yaw)

    n_transit = 55
    for t in range(n_transit):
        frac = (t + 1) / float(n_transit)
        wp_xy = start_tip[:2] + frac * (place_xy - start_tip[:2])
        wp_yaw = start_yaw + frac * dyaw
        step(ik_step(obs[2], np.r_[wp_xy, 0.145], wp_yaw, JAW_CLOSED_M, max_dq=0.085))
        obs = observe()

    _move_tip(
        observe, step, np.r_[place_xy, 0.145], rack_yaw, JAW_CLOSED_M,
        ticks=40, max_dq=0.065, tol_xyz=0.002, tol_yaw_rad=0.03,
    )
    res = _move_tip(
        observe, step, np.r_[place_xy, 0.090], rack_yaw, JAW_CLOSED_M,
        ticks=70, max_dq=0.060, tol_xyz=0.002, tol_yaw_rad=0.03,
    )
    ws, wr, q = res["obs"]
    cur_tip, _, _ = tip_pose(q)
    gap = finger_gap_m(q)
    arrived = bool(np.linalg.norm(cur_tip[:2] - place_xy) <= 0.010 and 0.018 <= gap <= 0.030)
    return dict(arrived=arrived, place_xy=place_xy.tolist(), gap_m=gap, tip_xyz=cur_tip.tolist(), obs=(ws, wr, q))


def execute_place(
    observe: Callable[[], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    step: Callable[[np.ndarray], None],
    nest_xy: np.ndarray,
    rack_axis: np.ndarray,
    grasp_mm: float,
) -> dict:
    """Descend gently with closed-loop Z carrot into rack opening, release only if seated, and withdraw."""
    axis = np.asarray(rack_axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    place_xy = np.asarray(nest_xy, dtype=np.float64) + (grasp_mm / 1000.0) * axis
    rack_yaw = float(atan2(axis[1], axis[0]))

    pre_obs = observe()
    obs = pre_obs
    prev_tip = None
    stalled = False
    stall_count = 0
    deflect_count = 0

    for t in range(180):
        _, _, q = obs
        cur_tip, _, _ = tip_pose(q)
        xy_err = float(np.linalg.norm(cur_tip[:2] - place_xy))
        if cur_tip[2] <= 0.020 and xy_err <= 0.003:
            break
        if t >= 12 and cur_tip[2] < 0.052:
            stall_count = (
                stall_count + 1
                if (prev_tip is not None and (prev_tip[2] - cur_tip[2]) < 0.00018 and cur_tip[2] > 0.024)
                else 0
            )
            deflect_count = deflect_count + 1 if xy_err > 0.0045 else 0
            if stall_count >= 10 or deflect_count >= 4:
                stalled = True
                break
        prev_tip = cur_tip
        carrot_z = max(0.018, float(cur_tip[2]) - 0.006)
        step(ik_step(q, np.r_[place_xy, carrot_z], rack_yaw, JAW_CLOSED_M, max_dq=0.060))
        obs = observe()

    lowest_obs = obs
    lowest_tip, _, _ = tip_pose(lowest_obs[2])
    gap = finger_gap_m(lowest_obs[2])
    min_tip_z = float(lowest_tip[2])
    xy_deflect = float(np.linalg.norm(lowest_tip[:2] - place_xy))

    if min_tip_z <= 0.024 and xy_deflect <= 0.0045 and gap >= 0.016:
        # Clear seat height reached without deflection: open smoothly and withdraw.
        released = True
        jammed = False
        _move_tip(observe, step, np.r_[place_xy, min_tip_z], rack_yaw, JAW_OPEN_M, ticks=22, max_dq=0.020)
        end_res = _move_tip(
            observe, step, np.r_[place_xy, 0.115], rack_yaw, JAW_OPEN_M,
            ticks=95, max_dq=0.080, tol_xyz=0.005,
        )
    else:
        # Obstructed or deflected: hold briefly at actual tip XY, then withdraw straight up.
        released = False
        jammed = True
        _move_tip(observe, step, np.r_[lowest_tip[:2], min_tip_z], rack_yaw, JAW_CLOSED_M, ticks=10, max_dq=0.020)
        end_res = _move_tip(
            observe, step, np.r_[lowest_tip[:2], 0.115], rack_yaw, JAW_CLOSED_M,
            ticks=95, max_dq=0.080, tol_xyz=0.005,
        )

    end_obs = end_res["obs"]
    return dict(
        released=released,
        jammed=jammed,
        stalled=stalled,
        min_tip_z_m=min_tip_z,
        xy_deflect_m=xy_deflect,
        gap_at_lowest_m=gap,
        pre_place_obs=pre_obs,
        lowest_obs=lowest_obs,
        end_obs=end_obs,
    )
