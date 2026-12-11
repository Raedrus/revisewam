"""Build anonymous terminal RGB panels and measure motion in the contact checks."""
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from training.rack_skills import workspace_camera

OUT = Path(__file__).resolve().parent
CAMERA = workspace_camera(1280, 960)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)


def read(path):
    return json.loads(path.read_text())


def projected_tab_end(path, axis):
    bgr = cv2.imread(str(path))
    mask = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), (12, 60, 85), (20, 255, 255))
    points = cv2.findNonZero(mask)
    if points is None:
        raise ValueError(f"No orange contour at {path}")
    uv = points[:, 0]
    rays = (np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(CAMERA.K).T) @ CAMERA.R.T
    xy = (CAMERA.eye + rays * ((.012 - CAMERA.eye[2]) / rays[:, 2])[:, None])[:, :2]
    pickup = (xy[:, 0] > .35) & (xy[:, 0] < .56) & (xy[:, 1] > -.16) & (xy[:, 1] < -.05)
    if pickup.sum() < 50:
        raise ValueError(f"No usable pickup contour at {path}")
    return float(np.quantile(xy[pickup] @ axis, .995) * 1000)


def contact_summary():
    contact = OUT / "contact_check"
    rows = []
    audit_paths = sorted((contact / "trials").glob("*/audit_meta.json"))
    for path in audit_paths:
        folder = path.parent
        meta = read(path)
        axis = np.array(meta["observed_pickup_axis"])
        start_file = folder/"light-close-workspace.png"
        end_file = folder/"stroke-end-workspace.png"
        try:
            slide = projected_tab_end(start_file, axis) - projected_tab_end(end_file, axis)
        except ValueError:
            slide = None
        hand = meta["measured_stroke_mm"]
        rows.append(dict(
            trial_id=folder.name, group=meta["group"], condition=meta["stop_condition"],
            dx_mm=meta["reset_jitter"][0], dy_mm=meta["reset_jitter"][1], yaw_deg=meta["reset_jitter"][2],
            tab_travel_rgb_mm=round(slide, 2) if slide is not None else None,
            fingertip_travel_encoder_mm=round(hand, 2),
            inferred_relative_slide_mm=round(hand - slide, 2) if slide is not None else None,
            lifted_encoder=meta["lifted_encoder"],
        ))
    if rows:
        with (contact / "contact-motion.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return rows


def review_sheets():
    rack = OUT / "pool_b_rack"
    dirs = sorted(path.parent for path in (rack / "trials").glob("*/record.json"))
    random.Random(86420).shuffle(dirs)
    if not dirs:
        return
    (rack / "rgb-review-key.json").write_text(json.dumps([d.name for d in dirs], indent=2) + "\n")
    for base in range(0, len(dirs), 6):
        page = dirs[base:base+6]
        canvas = Image.new("RGB", (942, 34+len(page)*159), "#f7f7f2")
        draw = ImageDraw.Draw(canvas)
        for col, label in enumerate(("Arrival wrist", "Settled workspace", "Settled far-end")):
            draw.text((38+300*col, 7), label, font=FONT, fill="#1b2e37")
        for i, folder in enumerate(page, start=base+1):
            row_y = 34+159*(i-base-1)
            record = read(folder/"record.json")
            draw.text((8,row_y+9), str(i), font=FONT, fill="#1b2e37")
            for col, name in enumerate(("arrival-wrist", "settled-workspace", "settled-outcome")):
                with Image.open(folder/f"{name}.png") as im:
                    if name == "settled-workspace":
                        u, v = CAMERA.project(np.r_[record["carry_goal_pose"][:2], .01])
                        im = im.crop((int(u)-165, int(v)-189, int(u)+165, int(v)+110))
                    if name == "settled-outcome":
                        im = im.crop((354, 160, 893, 675))
                    im.thumbnail((296,155),Image.Resampling.LANCZOS)
                    canvas.paste(im,(38+300*col+(296-im.width)//2,row_y))
        canvas.save(rack / f"rgb-review-{base//6+1}.jpg", quality=97)


if __name__ == "__main__":
    for row in contact_summary():
        print(row)
    review_sheets()
