"""Calibration and sensor-only geometry, extracted from 42667e1 rack_skills without motor routines."""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2
from typing import Tuple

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

def resize(rgb, box=None):
    if box:
        x0,y0,x1,y1 = box
        rgb=rgb[y0:y1,x0:x1]
    return cv2.resize(rgb,(128,128), interpolation=cv2.INTER_AREA)


def images(workspace,wrist):
    if any(x.shape!=(960,1280,3) or x.dtype!=np.uint8 for x in (workspace,wrist)):
        raise ValueError("Invalid camera")
    return np.stack((resize(workspace,(260,260,620,620)),resize(wrist,(192,288,1088,864)),
                     resize(wrist,(384,307,896,538)),nest_crop(workspace)))


def pickup_frame(workspace,wrist,q):
    # The rack-free protocol must not rely on a visible nest.
    hsv=((12,60,85),(20,255,255))
    ws_cam=workspace_camera(1280,960)
    wr_cam=wrist_camera(ws_cam,q)
    ws,_=_largest_box(workspace,*hsv,"tab")
    wr,_=_largest_box(wrist,*hsv,"tab")
    xyz,error=_triangulate(ws_cam,ws,wr_cam,wr)
    if not np.isfinite(xyz).all() or error>.015:
        raise ValueError("Tab not localized")
    _,axis=_world_box(ws_cam,workspace,*hsv,xyz[2],"tab")
    return xyz,axis


def nest_crop(workspace):
    cam=workspace_camera(1280,960)
    center=np.array((.340,.115))
    corners=np.array([[-.08,-.052],[.08,-.052],[.08,.052],[-.08,.052]])+center
    src=np.float32([cam.project(np.r_[xy,.0085]) for xy in corners])
    dst=np.float32([(0,0),(383,0),(383,255),(0,255)])
    return resize(cv2.warpPerspective(workspace,cv2.getPerspectiveTransform(src,dst),(384,256)))

