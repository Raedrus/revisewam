"""Validate the handoff without opening audit metadata in the public-file check."""
import hashlib
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent.parent


def read(path):
    return json.loads(path.read_text())


def require_image(path, size):
    frame = cv2.imread(str(path))
    if frame is None or frame.shape != (*size[::-1], 3) or frame.dtype != np.uint8:
        raise ValueError(f"Unexpected image shape or dtype at {path}")
    return frame


def pool_check(pool, manifest):
    is_rack = pool == "pool_b_rack"
    schema = manifest["contract"][pool]
    width, height = manifest["capture"]["raw_rgb_wh"]
    folders = sorted(f.parent for f in (OUT / pool / "trials").glob("*/record.json"))
    assert len(folders) == manifest["counts"][pool], (pool, len(folders))
    group_key = "matched_hold_group" if is_rack else "session_group"
    groups = Counter()
    labels = Counter()
    kept = Counter()
    orange_crop_contours = []
    for folder in folders:
        record = read(folder / "record.json")
        assert set(record) == set(schema["record_fields"]), folder
        assert folder.name == record["trial_id"], folder
        assert len(record["carry_goal_pose"]) == 3 and np.isfinite(record["carry_goal_pose"]).all(), folder
        assert type(record["arrived_encoder"]) is bool, folder
        groups[record[group_key]] += 1
        kept["arrived_encoder"] += record["arrived_encoder"]
        if not is_rack:
            kept["lifted_encoder"] += record["lifted_encoder"]
            assert record["grasp_offset_mm"] in (-12, 12, 32)
        for name in schema["model_images"]:
            crop = name == "prepickup-nest-crop.png"
            frame = require_image(folder / name, (384, 256) if crop else (width, height))
            if crop:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                mask = cv2.inRange(hsv, (12, 60, 85), (20, 255, 255))
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                area = max((cv2.contourArea(c) for c in contours), default=0)
                if area > 80:
                    orange_crop_contours.append([folder.name, area])
        with np.load(folder/"encoders.npz", allow_pickle=False) as archive:
            assert set(archive.files)==set(schema["encoders"]), folder
            for name, shape in schema["encoders"].items():
                array = archive[name]
                assert list(array.shape) == shape and array.dtype == np.float32 and np.isfinite(array).all(), (folder, name)
        if is_rack:
            label = read(folder / "labels.json")
            assert set(label) == {"visual_seat"} and label["visual_seat"] in ("seated","missed","unknown")
            labels[label["visual_seat"]] += 1
    assert len(groups) == (12 if is_rack else 6) and set(groups.values()) == ({2} if is_rack else {3})
    return dict(episodes=len(folders), groups=len(groups), labels=dict(labels),
                encoder_flags=dict(kept), orange_crop_contours_over_80px=orange_crop_contours)


def audit_checks(manifest):
    for relative, expected in manifest["skill_sha256"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected, relative
    for pool in ("pool_b_rack","pool_a_tray"):
        for path in (OUT/pool/"trials").glob("*/audit_meta.json"):
            meta = read(path)
            ticks = meta["arrival_hist_ticks"]
            assert ticks == list(range(ticks[-1]-3,ticks[-1]+1))
            assert "held_offset_mm" not in meta
    with (OUT/"contact_check/contact-motion.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 9 and Counter(r["condition"] for r in rows) == {"free":3,"stop_close":3,"stop_far":3}
    return {mode: [float(r["inferred_relative_slide_mm"]) for r in rows if r["condition"]==mode]
            for mode in ("free","stop_close","stop_far")}


if __name__ == "__main__":
    manifest = read(OUT/"manifest.json")
    status = {pool: pool_check(pool, manifest) for pool in ("pool_a_tray","pool_b_rack")}
    status["contact_inferred_slide_mm"] = audit_checks(manifest)
    (OUT/"verification.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))
