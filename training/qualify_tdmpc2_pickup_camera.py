"""Qualify single-view 64x64 finger observability using paused paired renders."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

from .qualify_tdmpc2_pickup_planner import BASELINE
from .tdmpc2_panda_online import PandaPixels, write_json
from .tdmpc2_rgb import camera_pixels
from .tdmpc2_train import ROOT


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def source_poses():
    expert = ROOT / "outputs/task1_rig2"
    index = json.loads((expert / "index.json").read_text())
    for split in ("train", "test"):
        seen = set()
        for entry in index:
            if entry["split"] != split or entry["layout_id"] in seen:
                continue
            seen.add(entry["layout_id"])
            relative = Path(entry["path"]) / "trajectory.jsonl"
            rows = read_rows(expert / relative)
            for phase, source in (("home", "Start"), ("approach", "Approach"),
                                  ("pickup", "Grasp"), ("lift", "Lift")):
                candidates = [i for i, row in enumerate(rows) if row["phase"] == source]
                if phase == "lift":
                    candidates = [i for i in candidates if rows[i]["cube_held"]] or candidates
                frame = candidates[len(candidates) // 2] if phase != "pickup" else candidates[-1]
                yield dict(source=f"expert_{split}", layout=entry["layout_id"], phase=phase, frame=frame,
                           trace=str(expert / relative), row=rows[frame])
            if len(seen) == 8:
                break
    for path in sorted((BASELINE / "held-out-eight").glob("layout-*.jsonl")):
        rows = read_rows(path)
        closest = min(range(1, len(rows)), key=lambda i: PandaPixels.grasp_distance(rows[i]))
        for phase, frame in (("home", 0), ("approach", closest // 2), ("closest", closest)):
            yield dict(source="online_held_out", layout=path.stem, phase=phase, frame=frame,
                       trace=str(path), row=rows[frame])


def project(points, eye, look, intrinsic):
    forward = np.subtract(look, eye)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    delta = np.asarray(points) - eye
    depth = delta @ forward
    return np.column_stack(((intrinsic[0, 0] * (delta @ right) / depth + intrinsic[0, 2]) / 10,
                            (intrinsic[1, 1] * (delta @ down) / depth + intrinsic[1, 2]) / 10 + 8))


def cube_blob(frame, expected):
    hsv = cv2.cvtColor(frame.transpose(1, 2, 0), cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (4, 100, 75), (26, 255, 255))
    n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    matches = [(int(stats[i, -1]), float(np.linalg.norm(centers[i] - expected))) for i in range(1, n)]
    return max((match for match in matches if match[1] <= 7), default=(0, None))


def image_evidence(stack, finger, cube):
    assert stack.shape == (4, 3, 64, 64) and stack.dtype == np.uint8
    a1, left, right, a2 = stack.astype(np.float32)
    midpoint = (a1 + a2) / 2
    region_midpoint = np.round(finger).astype(int)
    signal = []
    for idx, changed in enumerate((left, right)):
        x, y = region_midpoint[idx]
        x_lo, x_hi = max(0, x - 6), min(64, x + 7)
        y_lo, y_hi = max(8, y - 6), min(56, y + 7)
        complete = bool(1 <= x < 63 and 9 <= y < 55)
        if x_hi <= x_lo or y_hi <= y_lo:
            signal.append(dict(finger_center_visible=False, signal=None, noise=None, corrected_signal=0.))
            continue
        region = (slice(None), slice(y_lo, y_hi), slice(x_lo, x_hi))
        score = float(np.abs(changed[region] - midpoint[region]).mean())
        noise = float(np.abs(a1[region] - a2[region]).mean()) / 2
        signal.append(dict(finger_center_visible=complete, signal=score, noise=noise,
                           corrected_signal=max(0., score - noise)))
    cube_px, error = cube_blob(stack[0], cube[0])
    return dict(cube_orange_pixels=cube_px, cube_centroid_error_pixels=error, cube_visible=cube_px >= 8, fingers=signal)


def capture(scene, row, warm_renders=5):
    from isaaclab.utils.math import quat_apply
    from omni.physx import get_physx_interface
    from sim.cameras import read_rgb
    from sim.workspace_mount import WORKSPACE_MOUNTS

    stock = torch.tensor([row["joint_pos"]], dtype=torch.float32)
    fixed_quat = row.get("cube_quat_wxyz", [1., 0., 0., 0.])
    cube = torch.tensor([row["cube_pos_m"] + fixed_quat], dtype=torch.float32)
    finger_bodies = [scene.robot.body_names.index(f"panda_{side}finger") for side in ("left", "right")]
    names = {"stock": "workspace", "close": "comparison"}
    profiles = {"stock": "front_oblique", "close": "pickup_close"}
    render_cameras = {label: scene.cameras[name] for label, name in names.items()}
    positions, model = {}, defaultdict(list)
    sizes = []
    initial_tick = scene.step_index
    for i, edit in enumerate((None, 7, 8, None)):
        sample = stock.clone()
        if edit is not None:
            sample[0, edit] += -.01 if sample[0, edit] > .03 else .01
            sizes.append(float(1000 * (sample[0, edit] - stock[0, edit])))
        scene.robot.write_joint_state_to_sim(sample, torch.zeros_like(sample))
        scene.cube.write_root_pose_to_sim(cube)
        scene.cube.write_root_velocity_to_sim(torch.zeros((1, 6)))
        scene.sim.physics_sim_view.update_articulations_kinematic()
        get_physx_interface().update_transformations(False, True)
        for _ in range(warm_renders):
            scene.sim.render()
        for camera in render_cameras.values():
            camera.update(1 / 30, force_recompute=True)
        frames = read_rgb(render_cameras)
        assert scene.step_index == initial_tick
        torch.testing.assert_close(scene.robot.data.joint_pos, sample, atol=1e-7, rtol=0)
        torch.testing.assert_close(scene.cube.data.root_pose_w, cube, atol=1e-7, rtol=0)
        for label, frame in frames.items():
            model[label].append(camera_pixels(frame))
            if i == 0:
                robot = scene.robot.data
                tip_offset = torch.tensor([[0., 0., .035], [0., 0., .035]])
                tips = robot.body_pos_w[0, finger_bodies] + quat_apply(robot.body_quat_w[0, finger_bodies], tip_offset)
                k = render_cameras[label].data.intrinsic_matrices[0].numpy()
                eye, look = WORKSPACE_MOUNTS[profiles[label]]
                finger = project(tips.numpy(), eye, look, k)
                cube_px = project(cube[:, :3].numpy(), eye, look, k)
                positions[label] = dict(finger=finger, cube=cube_px)
    evidence = {label: image_evidence(np.asarray(model[label]), **positions[label]) for label in names}
    projections = {label: {key: value.tolist() for key, value in positions[label].items()} for label in names}
    return evidence, dict(model), sizes, projections


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["source"], row["phase"])].append(row)
    summary = {}
    for (source, phase), samples in groups.items():
        result = {}
        for view in ("stock", "close"):
            evidence = [sample["evidence"][view] for sample in samples]
            fingers = [finger for row in evidence for finger in row["fingers"]]
            result[view] = dict(poses=len(samples), cube_visible=sum(row["cube_visible"] for row in evidence),
                visible_finger_centres=sum(finger["finger_center_visible"] for finger in fingers),
                median_corrected_signal=float(np.median([finger["corrected_signal"] for finger in fingers])),
                median_repeat_noise=float(np.median([finger["noise"] or 0. for finger in fingers])))
        stock, close = result["stock"], result["close"]
        result["close_to_stock_corrected_signal"] = close["median_corrected_signal"] / max(1e-8, stock["median_corrected_signal"])
        summary[f"{source}/{phase}"] = result
    return summary


def preview(model, path):
    def picture(frame):
        return Image.fromarray(frame.transpose(1, 2, 0)).resize((192, 192), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (768, 450), (236, 236, 236))
    draw = ImageDraw.Draw(canvas)
    for row, label in enumerate(("stock", "close")):
        for col, state in enumerate(("reference", "left ±10 mm", "right ±10 mm", "reference again")):
            canvas.paste(picture(model[label][col]), (192 * col, 225 * row + 25))
            draw.text((192 * col + 4, 225 * row + 6), f"{label} / {state}", fill=(20, 20, 20))
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false").app
    try:
        from sim.scene import CarryScene
        from sim.workspace_mount import WORKSPACE_MOUNTS

        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        scene = CarryScene(workspace_profile="front_oblique", compare_workspace_profile="pickup_close")
        rows, stock, close = [], [], []
        previewed = set()
        for i, pose in enumerate(source_poses()):
            if args.limit is not None and i >= args.limit:
                break
            physical = pose.pop("row")
            evidence, model, sizes, projections = capture(scene, physical)
            key = (pose["source"], pose["phase"])
            if key not in previewed:
                previewed.add(key)
                preview(model, args.output / f"{key[0]}-{key[1]}.png")
            stock.append(model["stock"])
            close.append(model["close"])
            rows.append(dict(**pose, joint_pos=physical["joint_pos"], cube_pos_m=physical["cube_pos_m"],
                             cube_quat_wxyz=physical.get("cube_quat_wxyz"), finger_edits_mm=sizes,
                             projected=projections, evidence=evidence))
            if (i + 1) % 8 == 0:
                print(f"{i+1} matched poses", flush=True)
        summary = summarize(rows)
        criteria = dict(
            all_heldout_home_cubes_visible=all(summary[key]["close"]["cube_visible"] == summary[key]["close"]["poses"]
                for key in ("expert_test/home", "online_held_out/home")) if args.limit is None else None,
            all_heldout_task_views_preserve_stock_cube_visibility=all(x["close"]["cube_visible"] >= x["stock"]["cube_visible"]
                for key, x in summary.items() if key.startswith(("expert_test/", "online_held_out/"))),
            heldout_approach_pickup_signal_improves_20_percent=all(summary[key]["close_to_stock_corrected_signal"] >= 1.20
                for key in ("expert_test/approach", "expert_test/pickup", "online_held_out/approach")) if args.limit is None else None,
        )
        np.savez_compressed(args.output / "paired-rgb.npz", stock=np.asarray(stock), close=np.asarray(close))
        write_json(args.output / "summary.json", dict(poses=len(rows), render_state_order=["A1", "B-left", "B-right", "A2"],
            crop="13×13 production-pixel neighbourhood of each projected fingertip; clipped at padding", camera_poses={
                name: WORKSPACE_MOUNTS[name] for name in ("front_oblique", "pickup_close")},
            qualification_checks=criteria, qualified=all(value is True for value in criteria.values()),
            groups=summary, measurements=rows))
    except BaseException:
        import os
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
