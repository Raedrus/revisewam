import cv2
import numpy as np
from training.rack_skills import tip_pose, workspace_camera, wrist_camera

TAB_LEN_MM = 90.0
TAB_HALF_H_M = 0.006


def held_offset(obs):
    """Estimate longitudinal in-hand tab offset (mm) with two-edge Z compensation."""
    _, rgb, q = obs
    mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), (12, 60, 85), (20, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No visible tab in wrist image")
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    tip, rot, _ = tip_pose(q)
    cam = wrist_camera(workspace_camera(rgb.shape[1], rgb.shape[0]), q)

    def eval_zc(dz_c):
        p_far = cam.on_plane([x + w / 2.0, float(y)], tip[2] + dz_c + TAB_HALF_H_M)
        p_near = cam.on_plane([x + w / 2.0, float(y + h - 1)], tip[2] + dz_c - TAB_HALF_H_M)
        xf = float((p_far - tip) @ rot[:, 0]) * 1000.0
        xn = float((p_near - tip) @ rot[:, 0]) * 1000.0
        return xn - xf, -0.5 * (xf + xn)

    best_err = float("inf")
    best_mid = 0.0
    for dz_c in np.linspace(-0.020, 0.010, 601):
        span, mid = eval_zc(float(dz_c))
        err = abs(span - TAB_LEN_MM)
        if err < best_err:
            best_err = err
            best_mid = mid
    return float(best_mid)
