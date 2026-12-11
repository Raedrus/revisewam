"""Post-scoring RGB estimate of tab depth for the +32 mm close branches."""
import cv2
import numpy as np

from training.breakaway_hold_repair.diagnose import hand_view
from training.rack_skills import tip_pose, workspace_camera, wrist_camera

from .common import OUT, log, read, write


def estimate_depth(image, q):
    # Use the two-edge geometry of mini-pilot-v2/held_offset.py and retain the best Z.
    orange = cv2.inRange(cv2.cvtColor(image, cv2.COLOR_RGB2HSV), (12, 60, 85), (20, 255, 255))
    contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    tip, rot, _ = tip_pose(q)
    camera = wrist_camera(workspace_camera(image.shape[1], image.shape[0]), q)
    mid_x = x + w / 2
    best = None
    for depth in np.linspace(-.020, .010, 601):
        upper = camera.on_plane([mid_x, float(y)], tip[2] + depth + .006)
        lower = camera.on_plane([mid_x, float(y+h-1)], tip[2] + depth - .006)
        span_error = abs(float((lower-upper) @ rot[:, 0]) * 1000 - 90)
        if best is None or span_error < best[0]:
            best = span_error, float(depth * 1000)
    return dict(depth_mm=best[1], span_residual_mm=best[0])


def run():
    result = read(OUT / "results/prepickup.json")
    rows = {}
    for scene in result["scenes"].values():
        outcome = scene["outcomes"]["32"]
        if scene["pickup_condition"] != "close" or not outcome["arrived"]:
            continue
        trial = OUT / "prepickup/trials" / outcome["trial_id"]
        rgb, _, _ = hand_view(trial / "arrival-wrist.png")
        with np.load(trial / "encoders.npz", allow_pickle=False) as enc:
            rows[scene["scene_id"]] = estimate_depth(rgb, enc["q_arrival_hist"][-1])
    write(OUT / "results/arrival-depth.json", rows)


if __name__ == "__main__":
    log("arrival_depth")
    run()
