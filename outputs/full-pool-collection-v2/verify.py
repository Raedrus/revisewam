"""Verify planned attempts, split isolation, native loader inputs, and RGB audit evidence."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from plan import CODE, GOALS, PILOT, ROOT, STOPS, digest, read, write
from training.rack_skills import finger_gap_m, tip_pose
from training.world_model.dataset import (
    IMG_SIZE, PICKUP_WS_CROP_FRAC, PoolADataset, PoolBDataset, _load_rgb,
)

spec = importlib.util.spec_from_file_location("pilot_visual_review", PILOT / "review.py")
pilot_review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot_review)


def only_counts(counter):
    return {str(key): value for key, value in sorted(counter.items())}


def rgb(path, size=(1280, 960)):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert frame is not None and frame.shape == (*size[::-1], 3), path
    assert frame.std() > 4, path
    return frame


def visibility(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)[:32, 15:360]
    noise = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.5)).mean()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    brass = cv2.inRange(hsv, (19, 70, 95), (42, 255, 255))
    _, cc, stats, center = cv2.connectedComponentsWithStats(brass)
    i = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1 if cc.max() else 0
    orange = cv2.inRange(hsv, (12, 60, 85), (18, 255, 255))
    contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return dict(flat_patch_noise=float(noise), brass_area_px=int(stats[i, cv2.CC_STAT_AREA]) if i else 0,
                brass_center_px=center[i].tolist() if i else None,
                orange_area_px=max((cv2.contourArea(c) for c in contours), default=0))


def color_guide_audit(rows, root):
    by_side = defaultdict(list)
    for row in rows:
        by_side[row["side"]].append(row)
    montage = Image.new("RGB", (9 * 192, len(by_side) * 155), "white")
    draw = ImageDraw.Draw(montage)
    geom = {}
    for y, (side, side_rows) in enumerate(sorted(by_side.items())):
        grouped = defaultdict(list)
        for row in side_rows:
            grouped[(row["lip_x_mm"], row["guide_abs_x_mm"])].append(row)
        reps = {}
        for i, ((lip, guide), members) in enumerate(sorted(grouped.items())):
            data = [rgb(root / "trials" / m["trial_id"] / "prepickup-nest-crop.png", (384, 256))
                    for m in members]
            avg = np.median(data, axis=0).astype(np.uint8)
            v = visibility(avg)
            reps[(lip, guide)] = avg
            same_setting_mae = [float(np.abs(frame.astype("float32") - avg).mean()) for frame in data]
            geom[f"{side}/{lip}/{guide}"] = dict(v, same_geometry_mae_max=max(same_setting_mae),
                                                **dict(attempts=len(members)))
            draw.text((i * 192 + 8, y * 155 + 4), f"{side} | lip {lip:+} | guide {guide}", fill="black")
            pic = Image.fromarray(cv2.cvtColor(avg, cv2.COLOR_BGR2RGB))
            montage.paste(pic.resize((192, 128)), (i * 192, y * 155 + 23))
        for (lip, guide), avg in reps.items():
            if (lip, 35) not in reps or guide == 35:
                continue
            change = np.max(np.abs(avg.astype("float32") - reps[(lip, 35)]), axis=2)
            # The upper rail remains unoccluded on both sides. Count visible
            # movement independently at its two ends in the calibrated crop.
            geom[f"{side}/{lip}/{guide}"]["upper_guide_changed_px_vs_35"] = [
                int((change[55:110, x0:x1] >= 12).sum()) for x0, x1 in ((56, 172), (207, 323))
            ]
    montage.save(root / "audit/geometry-visibility.png")
    return geom


def motion(audit_dir, meta):
    paths = [audit_dir / f"{stage}-workspace.png" for stage in ("light-close", "stroke-end")]
    if not all(p.is_file() for p in paths):
        return dict(error=meta.get("localization_error", "missing breakaway checkpoint"))
    axis = np.array(meta["observed_pickup_axis"])
    with np.load(audit_dir / "motion-encoders.npz", allow_pickle=False) as enc:
        a, b = (tip_pose(enc[stage])[0] for stage in ("light_close", "stroke_end"))
        stroke = float((a - b)[:2] @ axis * 1000.)
    assert abs(meta["measured_stroke_mm"] - stroke) < .01
    try:
        start, end = (pilot_review.projected_tab_end(path, axis) for path in paths)
    except ValueError as error:
        return dict(error=str(error), fingertip_travel_mm=stroke)
    return dict(fingertip_travel_mm=round(stroke, 4), tab_travel_rgb_mm=round(start - end, 4),
                relative_slide_mm=round(stroke - (start - end), 4))


def pickup_view(path):
    image = _load_rgb(path, PICKUP_WS_CROP_FRAC, IMG_SIZE)
    assert image.shape == (3, 128, 128)
    pixels = np.rint(image.transpose(1, 2, 0) * 255).astype(np.uint8)
    hsv = cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (40, 80, 40), (90, 255, 255))
    y, x = mask.nonzero()
    return dict(green_pixels=len(x), center_xy_px=[float(x.mean()), float(y.mean())] if len(x) else None)


def verify(root):
    manifest = read(root / "manifest.json")
    groups = read(root / "groups.json")
    sessions = read(root / "audit/jobs.json")
    rack = manifest["collection_mode"] != "a"
    for line in (root / "manifest.sha256").read_text().splitlines():
        checksum, relative = line.split(maxsplit=1)
        assert digest(root / relative) == checksum, relative
    for path, expected in (manifest["skill_sha256"] | manifest["collection_sha256"]).items():
        assert digest(ROOT / path) == expected, path
    for path, expected in manifest["pilot_sha256"].items():
        assert digest(PILOT / path) == expected, path
    if manifest["collection_mode"] in ("a", "b"):
        proof = root.parent / "fixture-a-first-reset-qualification-v2" / "startup-verification.json"
        assert manifest["startup_verification_sha256"] == digest(proof) and read(proof)["passed"]
    if manifest["collection_mode"] == "b":
        assert manifest["qualification_sha256"] == digest(root.parent / "fixture-a-adjustable-qualification-v1"
                                                          / "qualification.json")
    assert [s["session_id"] for s in sessions] == manifest["session_order"]
    by_id = {}
    split_counts = {}
    reset_to_group = {}
    all_groups = set()
    for split, ms in groups.items():
        ids = [s["session_id"] for s in ms]
        actual = [s for s in sessions if s["split"] == split]
        assert len(ids) == len(set(ids)) and ids == [s["session_id"] for s in actual]
        split_counts[split] = {"episodes": 0, "sessions": len(ids), "groups": 0}
        for sess, session in zip(ms, actual, strict=True):
            jobs = session["jobs"]
            session_groups = {j["group"] for j in jobs}
            assert set(sess["groups"]) == session_groups and all_groups.isdisjoint(session_groups)
            all_groups |= session_groups
            assert sess["trial_ids"] == [j["trial_id"] for j in jobs]
            split_counts[split]["episodes"] += len(jobs)
            split_counts[split]["groups"] += len(session_groups)
            for job in jobs:
                id_ = job["trial_id"]
                assert id_ not in by_id
                by_id[id_] = (job, sess["session_id"], split)
                reset = tuple(job["reset_jitter"])
                assert reset_to_group.setdefault(reset, job["group"]) == job["group"], job

    attempts = sorted((root / "trials").glob("*"))
    assert set(by_id) == {p.name for p in attempts}, (len(by_id), len(attempts))
    assert len(attempts) == manifest["count"]
    pilot_ids = {p.parent.name for p in PILOT.glob("*/trials/*/record.json")}
    pilot_resets = {tuple(j["reset_jitter"]) for batch in read(PILOT / "jobs.audit.json").values() for j in batch}
    assert set(by_id).isdisjoint(pilot_ids) and set(reset_to_group).isdisjoint(pilot_resets)
    for sibling in ("fixture-a-adjustable-qualification-v1", "pool-a-v1", "pool-b-fixture-a-v1",
                    "pool-a-v1-startup-fault", "pool-b-fixture-a-v1-startup-fault"):
        other = root.parent / sibling / "audit/jobs.json"
        if other.exists() and other.parent.parent != root:
            other_jobs = [j for s in read(other) for j in s["jobs"]]
            assert set(by_id).isdisjoint(j["trial_id"] for j in other_jobs)
            assert set(reset_to_group).isdisjoint(tuple(j["reset_jitter"]) for j in other_jobs)
            assert all_groups.isdisjoint(j["group"] for j in other_jobs)

    schema = manifest["contract"]
    cell_counts = Counter()
    counts = Counter()
    misses = Counter()
    labels = defaultdict(Counter)
    pass_fail = []
    rows = []
    by_group = defaultdict(list)
    trial_hashes = {}
    split_groups = defaultdict(set)
    for folder in attempts:
        trial_id = folder.name
        job, session, split = by_id[trial_id]
        expected_files = set(schema["model_images"]) | {"record.json", "encoders.npz"}
        if rack:
            expected_files.add("labels.json")
        assert {p.name for p in folder.iterdir()} == expected_files, folder
        record = read(folder / "record.json")
        assert set(schema["record_fields"]) == set(record), folder
        assert record["trial_id"] == trial_id and record["carry_goal_pose"] == GOALS[job["side"]]
        group_field = "matched_hold_group" if rack else "session_group"
        assert job["group"] == record[group_field]
        assert type(record["arrived_encoder"]) is bool
        for f in schema["model_images"]:
            rgb(folder / f, (384, 256) if f == "prepickup-nest-crop.png" else (1280, 960))
        with np.load(folder / "encoders.npz", allow_pickle=False) as enc:
            assert set(enc.files) == set(schema["encoders"])
            for name, shape in schema["encoders"].items():
                assert enc[name].shape == tuple(shape) and enc[name].dtype == np.float32
                assert np.isfinite(enc[name]).all()
            hist = enc["q_arrival_hist"]
            assert np.allclose(tip_pose(hist[-1])[0], enc["tip_arrival"], atol=1e-7)
            if record["arrived_encoder"]:
                assert .018 <= finger_gap_m(hist[-1]) <= .030
            q_changes = float(np.abs(np.diff(hist, axis=0)).max())
        audit_dir = root / "audit/trials" / trial_id
        meta = read(audit_dir / "audit_meta.json")
        assert all(meta[k] == value for k, value in job.items()) and meta["session_id"] == session
        assert meta["startup_physics_ticks"] == manifest["capture"]["startup_physics_ticks"] == 6
        at = meta["arrival_capture_tick"]
        assert meta["arrival_hist_ticks"] == list(range(at - 3, at + 1))
        assert np.isfinite(q_changes)
        counts["histories_with_nonidentical_encoder_rows"] += q_changes > 0
        counts["arrived_encoder"] += record["arrived_encoder"]
        counts["lifted_encoder"] += meta["lifted_encoder"]
        for flag in ("localization_error", "hold_reader_error", "arrival_hold_reader_error"):
            if flag in meta:
                misses[flag] += 1
        split_groups[split].add(job["group"])
        row = dict(trial_id=trial_id, side=job["side"], split=split, group=job["group"],
                   arrived_encoder=record["arrived_encoder"], lifted_encoder=meta["lifted_encoder"])
        if rack:
            outcome = read(folder / "labels.json")
            assert set(outcome) == {"visual_seat"}
            label = outcome["visual_seat"]
            assert label in ("seated", "missed", "unknown")
            labels[split][label] += 1
            labels["all"][label] += 1
            score = root / "scoring" / trial_id
            for name in schema["scoring_only"]:
                rgb(score / name)
            assert meta["place_executed"] == record["arrived_encoder"]
            assert meta["settled_tick"] - meta["settle_start_tick"] == 45
            if meta["place_executed"]:
                assert meta["place_start_tick"] == at < meta["withdrawal_end_tick"] == meta["settle_start_tick"]
                counts["place_executed"] += 1
                counts["release_reported"] += meta["executor_release"]
                counts["withdrawal_tip_above_105mm"] += meta["withdrawal_tip_z_m"] >= .105
                if meta["withdrawal_tip_z_m"] < .105:
                    pass_fail.append([trial_id, "withdrawal encoder tip under 105 mm"])
            crop = visibility(rgb(folder / "prepickup-nest-crop.png", (384, 256)))
            if crop["flat_patch_noise"] >= .25 or crop["brass_area_px"] < 100 or crop["orange_area_px"] > 80:
                pass_fail.append([trial_id, "nest crop quality", crop])
            row.update(lip_x_mm=job["lip_x_mm"], guide_abs_x_mm=job["guide_abs_x_mm"],
                       grasp_offset_mm=job["grasp_offset_mm"], label=label, **crop)
            cell = (job["side"], job["lip_x_mm"], job["guide_abs_x_mm"], job["grasp_offset_mm"])
        else:
            assert type(record["lifted_encoder"]) is bool and record["lifted_encoder"] == meta["lifted_encoder"]
            assert record["grasp_offset_mm"] == job["grasp_offset_mm"]
            condition = job["stop_condition"]
            assert job["stop_gap_mm"] == STOPS[condition]
            view = pickup_view(folder / "start-workspace.png")
            if (condition == "free" and view["green_pixels"] != 0) or (
                    condition != "free" and view["green_pixels"] < 30):
                pass_fail.append([trial_id, "actual pickup input stop visibility", view])
            row.update(condition=condition, grasp_offset_mm=job["grasp_offset_mm"], **view,
                       motion=motion(audit_dir, meta))
            cell = (job["side"], job["stop_condition"], job["grasp_offset_mm"])
        rows.append(row)
        by_group[job["group"]].append(row)
        cell_counts[cell] += 1
        channel_paths = sorted(folder.iterdir()) + sorted(audit_dir.iterdir())
        if rack:
            channel_paths += sorted(score.iterdir())
        for f in channel_paths:
            with f.open("rb") as stream:
                trial_hashes[str(f.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()

    native = PoolBDataset if rack else PoolADataset
    for split, expected in split_counts.items():
        kwargs = {"include_unknown": True} if rack else {}
        ds = native(root, split_groups=split_groups[split], **kwargs)
        assert len(ds) == expected["episodes"], split
        if len(ds):
            sample = ds[0]
            assert sample["q_arr_hist"].shape == (4, 9)
            assert sample["nest_crop" if rack else "ws_pickup"].shape == (3, 128, 128)

    results = dict(dataset=manifest["dataset"], attempts=len(attempts), split_counts=split_counts,
                   operation_counts=dict(counts), failure_diagnostics=dict(misses),
                   cell_counts=only_counts(cell_counts), checks_needing_review=pass_fail)
    if rack:
        for members in by_group.values():
            assert len({(r["side"], r["grasp_offset_mm"], r["split"]) for r in members}) == 1
            assert len({(r["lip_x_mm"], r["guide_abs_x_mm"]) for r in members}) == len(members)
        rev = read(root / "scoring/review-receipt.json")
        assert rev["review_count"] == len(attempts)
        assert rev["review_sha256"] == digest(root / "scoring/blind-review/labels.txt")
        assert rev["key_sha256"] == digest(root / "scoring/blind-review-key.json")
        for name, checksum in rev["panel_sha256"].items():
            assert checksum == digest(root / "scoring/blind-review" / name)
        results["labels"] = {k: dict(v) for k, v in labels.items()}
        results["geometry_visibility"] = color_guide_audit(rows, root)
    else:
        assert len(cell_counts) == 18 and len(set(cell_counts.values())) == 1
        comparisons = []
        for group, members in by_group.items():
            cond = {r["condition"]: r for r in members}
            assert len(members) == len(cond) == 3 and set(cond) == set(STOPS)
            a, b = (cond[key]["center_xy_px"] for key in ("stop_close", "stop_far"))
            distance = float(np.linalg.norm(np.subtract(a, b))) if a and b else None
            match = dict(group=group, close_to_far_distance_px=distance)
            if distance is None or distance < 10:
                pass_fail.append([group, "close versus far RGB separation", distance])
            if all("relative_slide_mm" in r["motion"] for r in members):
                values = {key: r["motion"]["relative_slide_mm"] for key, r in cond.items()}
                match["slide_mm_by_issued_stop"] = values
                if not (values["stop_close"] >= 20 and all(abs(values[k]) < 2 for k in ("free","stop_far"))):
                    pass_fail.append([group, "motion outside pilot margins", values])
            else:
                pass_fail.append([group, "incomplete matched slide estimate"])
            comparisons.append(match)
        results["matched_pickup_checks"] = comparisons
    results["trial_hashes_sha256"] = len(trial_hashes)
    write(root / "audit/rgb-and-encoder-checks.json", rows)
    with (root / "data.sha256").open("x") as stream:
        for path, checksum in sorted(trial_hashes.items()):
            stream.write(f"{checksum}  {path}\n")
    write(root / "verification.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    res = verify(args.dataset)
    print({k: v for k, v in res.items() if k in ("dataset", "attempts", "split_counts", "operation_counts",
                                                  "failure_diagnostics", "labels", "trial_hashes_sha256")})
