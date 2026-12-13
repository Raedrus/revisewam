"""Visible travel estimate from the canonical, unaugmented pickup RGB crop.

The camera sees the tab moving toward decreasing workspace X. Intersect pixel
centres with approximate horizontal surface planes as in the visibility probe.
A projected colour boundary is only a proxy for contact, especially within one
crop pixel (roughly 1.7 mm). This rule assumes the recorded palette and lighting.
"""
import cv2
import numpy as np
import torch

from training.rack_skills import workspace_camera
from training.world_model.dataset import PICKUP_WS_CROP_FRAC


STROKE_MM = 28.0


def _projected_xy(height_m):
    camera = workspace_camera(1280, 960)
    x0, y0, x1, y1 = np.array(PICKUP_WS_CROP_FRAC) * [1280, 960, 1280, 960]
    y, x = np.indices((128, 128))
    u = x0 - .5 + (x + .5) * (x1 - x0) / 128
    v = y0 - .5 + (y + .5) * (y1 - y0) / 128
    rays = np.stack((u, v, np.ones_like(u)), axis=-1) @ np.linalg.inv(camera.K).T @ camera.R.T
    points = camera.eye + rays * ((height_m - camera.eye[2]) / rays[..., 2:3])
    return points[..., 0] * 1000, points[..., 1] * 1000


_TAB_X, _TAB_Y = _projected_xy(.012)
_RACK_X, _RACK_Y = _projected_xy(.007)


def _tab(hsv):
    orange = cv2.inRange(hsv, (12, 60, 85), (20, 255, 255))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(orange)
    # Ignore small accents or isolated resampling artefacts. Require exactly
    # one elongated patch, wholly inside the crop, to localize the endpoint.
    ids = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= 120) + 1
    if len(ids) != 1:
        raise ValueError("Missing or ambiguous orange tab")
    x, y, w, h, _ = stats[ids[0]]
    mask = labels == ids[0]
    if (x == 0 or y == 0 or x+w == 128 or y+h == 128
            or np.ptp(_TAB_X[mask]) < 1.5 * np.ptp(_TAB_Y[mask])):
        raise ValueError("Clipped or malformed orange tab")
    return float(np.quantile(_TAB_X[mask], .01)), float(np.median(_TAB_Y[mask]))


def clearance_mm(ws_pickup: torch.Tensor) -> float:
    """Return signed visible edge separation, or 28 mm for a clear stroke."""
    if (not isinstance(ws_pickup, torch.Tensor) or ws_pickup.dtype != torch.float32
            or tuple(ws_pickup.shape) != (3, 128, 128)):
        raise ValueError("Expected float32 pickup RGB [3,128,128]")
    pixels = ws_pickup.detach().cpu().numpy().transpose(1, 2, 0)
    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
        raise ValueError("Expected finite unit-range pickup RGB")
    hsv = cv2.cvtColor(np.rint(pixels * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    endpoint, centre = _tab(hsv)
    # Bright green top only. Projecting the darker vertical wall on the top
    # plane would move its visible edge toward the tab.
    green = cv2.inRange(hsv, (40, 35, 200), (85, 255, 255))
    blue = cv2.inRange(hsv, (85, 25, 30), (125, 180, 220))
    gaps = []
    for mask, x, y in ((green, _TAB_X, _TAB_Y), (blue, _RACK_X, _RACK_Y)):
        lane = (np.abs(y - centre) <= 10) & (x <= endpoint + 3)
        points = x[lane & (mask != 0)]
        if len(points) >= 6:
            gaps.append(endpoint - float(np.quantile(points, .99)))
    if gaps:
        return min(gaps)

    # Do not equate missing evidence with an unobstructed view. Check for
    # visible neutral tabletop throughout the stroke before returning the cap.
    travel = endpoint - _TAB_X
    corridor = (np.abs(_TAB_Y - centre) <= 10) & (travel >= 2) & (travel <= STROKE_MM)
    table = (hsv[..., 1] < 35) & (hsv[..., 2] >= 120)
    if corridor.sum() < 120 or table[corridor].mean() < .9:
        raise ValueError("Unreadable obstacle or occluded slide corridor")
    return STROKE_MM


def feature(ws_pickup: torch.Tensor) -> float:
    """Fraction of one public stroke available before a visible obstacle."""
    return min(1.0, max(0.0, clearance_mm(ws_pickup) / STROKE_MM))
