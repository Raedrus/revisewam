"""Gate 0 qualification for sensor-only RackScene skills on Fixture A and Fixture B."""

from __future__ import annotations

import argparse
import itertools
import json
from math import atan2, cos, degrees, radians, sin
import os
from pathlib import Path
import sys
import traceback

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from training.rack_skills import (
    JAW_CLOSED_M,
    JAW_OPEN_M,
    execute_carry,
    execute_grasp,
    execute_place,
    localize_rack_scene,
    tip_pose,
    workspace_camera,
)

OUT = Path("/media/rae/Fuwei/TheOneWAM/outputs/rack-gate0-v1")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--fixture", choices=("A", "B"))
    p.add_argument("--side", choices=("right", "left"))
    p.add_argument("--lip", choices=("near", "far"))
    p.add_argument("--aggregate", action="store_true")
    return p.parse_args()


def _trial_id(fixture: str, side: str, lip: str, yaw: float, grasp_mm: int) -> str:
    return f"{fixture}_{side}_{lip}_yaw{int(round(yaw))}_g{grasp_mm:+d}"


def _rack_crop(ws_rgb: np.ndarray, side: str, width: int = 1280, height: int = 960) -> np.ndarray:
    cam = workspace_camera(width, height, "front_high_72")
    cy = 0.115 if side == "right" else -0.115
    u, v = cam.project(np.array([0.340, cy, 0.015]))
    x0 = int(np.clip(u - 210, 0, width - 420))
    y0 = int(np.clip(v - 165, 0, height - 330))
    return ws_rgb[y0 : y0 + 330, x0 : x0 + 420]


def _save_pair(folder: Path, tag: str, obs: tuple, side: str):
    ws, wr, _ = obs
    crop = cv2.resize(_rack_crop(ws, side), (320, 240), interpolation=cv2.INTER_AREA)
    wr_sm = cv2.resize(wr, (320, 240), interpolation=cv2.INTER_AREA)
    pair = np.hstack((crop, wr_sm))
    cv2.imwrite(str(folder / f"{tag}.jpg"), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))


def _wrap_deg(rad: float) -> float:
    return float(degrees((rad + np.pi) % (2.0 * np.pi) - np.pi))


def run_worker(fixture: str, side: str, lip: str):
    from isaaclab.app import AppLauncher

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false",
    ).app
    try:
        from omni.physx import get_physx_interface
        from sim.rack_scene import RackScene, TAB_START

        scene = RackScene(1280, 960, fixture=fixture, side=side, lip=lip, tab_yaw=0.0)
        rest = scene.robot.data.default_joint_pos.clone()
        publish = get_physx_interface().update_transformations

        def observe():
            publish(False, True)
            obs = scene.observe()
            return (
                obs["rgb"]["workspace"],
                obs["rgb"]["wrist"],
                np.array(obs["joint_positions"], dtype=np.float32),
            )

        def step(cmd: np.ndarray):
            t = torch.as_tensor(cmd, dtype=torch.float32, device=scene.robot.device).reshape(1, 9)
            scene.step(t, render=False)

        yaws = (0.0, 10.0) if side == "right" else (0.0,)
        grasps = (-12, 12)
        true_nest = np.array([0.340, 0.115 if side == "right" else -0.115], dtype=np.float64)

        trials_dir = OUT / "trials"
        trials_dir.mkdir(parents=True, exist_ok=True)
        worker_rows = []

        for yaw_deg, grasp_mm in itertools.product(yaws, grasps):
            tid = _trial_id(fixture, side, lip, yaw_deg, grasp_mm)
            tdir = trials_dir / tid
            tdir.mkdir(parents=True, exist_ok=True)

            scene.reset()
            pstate = scene.payload.data.default_root_state.clone()
            pstate[0, :3] = torch.tensor(TAB_START, dtype=torch.float32)
            half = radians(yaw_deg) / 2.0
            pstate[0, 3:7] = torch.tensor([cos(half), 0.0, 0.0, sin(half)], dtype=torch.float32)
            pstate[0, 7:] = 0.0
            scene.payload.write_root_pose_to_sim(pstate[:, :7])
            scene.payload.write_root_velocity_to_sim(pstate[:, 7:])
            scene.payload.reset()
            for _ in range(24):
                scene.step(rest, render=False)

            start_obs = observe()
            _save_pair(tdir, "start", start_obs, side)

            loc = localize_rack_scene(*start_obs)
            tab_err_mm = float(np.linalg.norm(loc["tab_xyz"][:2] - np.array(TAB_START[:2])) * 1000.0)
            nest_err_mm = float(np.linalg.norm(loc["nest_xy"] - true_nest) * 1000.0)

            grasp_res = execute_grasp(observe, step, loc["tab_xyz"], loc["tab_axis"], float(grasp_mm))
            _save_pair(tdir, "post_grasp", grasp_res["obs"], side)

            carry_res = execute_carry(observe, step, loc["nest_xy"], loc["rack_axis"], float(grasp_mm))
            _save_pair(tdir, "arrival", carry_res["obs"], side)

            place_res = execute_place(observe, step, loc["nest_xy"], loc["rack_axis"], float(grasp_mm))
            _save_pair(tdir, "lowest", place_res["lowest_obs"], side)

            # Settle 30 physics control steps after withdrawal before physical seating evaluation.
            hold_jaw = JAW_OPEN_M if place_res["released"] else JAW_CLOSED_M
            hold_cmd = np.r_[place_res["end_obs"][2][:7], hold_jaw, hold_jaw]
            for _ in range(30):
                step(hold_cmd)
            settled_obs = observe()
            _save_pair(tdir, "settled", settled_obs, side)

            end_tip, _, _ = tip_pose(settled_obs[2])
            tab_pos = scene.payload.data.root_pos_w[0].cpu().numpy().copy()
            tab_quat_wxyz = scene.payload.data.root_quat_w[0].cpu().numpy().copy()
            tab_euler = Rotation.from_quat(tab_quat_wxyz[[1, 2, 3, 0]]).as_euler("xyz")
            yaw_err_deg = abs(_wrap_deg(float(tab_euler[2])))
            rack_yaw_err_deg = abs(float(degrees(atan2(loc["rack_axis"][1], loc["rack_axis"][0]))))
            seat_xy_err_mm = float(np.linalg.norm(tab_pos[:2] - true_nest) * 1000.0)
            seat_z_m = float(tab_pos[2])

            seated = bool(
                place_res["released"]
                and float(end_tip[2]) >= 0.080
                and seat_xy_err_mm <= 4.0
                and abs(seat_z_m - 0.015) <= 0.003
                and yaw_err_deg <= 3.0
            )

            row = dict(
                trial=tid,
                fixture=fixture,
                side=side,
                lip=lip,
                tab_yaw_deg=float(yaw_deg),
                grasp_mm=int(grasp_mm),
                stereo_mismatch_mm=float(loc["stereo_mismatch_m"] * 1000.0),
                tab_loc_err_mm=tab_err_mm,
                nest_loc_err_mm=nest_err_mm,
                rack_yaw_err_deg=rack_yaw_err_deg,
                lifted=bool(grasp_res["lifted"]),
                arrived=bool(carry_res["arrived"]),
                min_tip_z_mm=float(place_res["min_tip_z_m"] * 1000.0),
                xy_deflect_mm=float(place_res["xy_deflect_m"] * 1000.0),
                released=bool(place_res["released"]),
                jammed=bool(place_res["jammed"]),
                stalled=bool(place_res["stalled"]),
                end_tip_z_mm=float(end_tip[2] * 1000.0),
                seat_xy_err_mm=seat_xy_err_mm,
                seat_z_mm=float(seat_z_m * 1000.0),
                seat_yaw_err_deg=yaw_err_deg,
                seated=seated,
            )
            worker_rows.append(row)
            print(json.dumps(row), flush=True)

        worker_file = OUT / f"worker_{fixture}_{side}_{lip}.json"
        worker_file.write_text(json.dumps(worker_rows, indent=2) + "\n")
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)


def aggregate():
    rows = []
    for f in sorted(OUT.glob("worker_*.json")):
        rows.extend(json.loads(f.read_text()))
    rows.sort(key=lambda r: (r["fixture"], r["side"], r["lip"], r["tab_yaw_deg"], r["grasp_mm"]))
    (OUT / "results.json").write_text(json.dumps(rows, indent=2) + "\n")

    # Build 1 sheet per (fixture, side)
    for fixture in ("A", "B"):
        for side in ("right", "left"):
            sub = [r for r in rows if r["fixture"] == fixture and r["side"] == side]
            if not sub:
                continue
            sheet_rows = []
            for r in sub:
                tdir = OUT / "trials" / r["trial"]
                cols = []
                for idx, tag in enumerate(("start", "post_grasp", "arrival", "lowest", "settled")):
                    img = cv2.imread(str(tdir / f"{tag}.jpg"))
                    if img is None:
                        img = np.full((240, 640, 3), 240, dtype=np.uint8)
                    label = (
                        f"{r['lip']} y={int(r['tab_yaw_deg'])} g={r['grasp_mm']:+d} | {tag}"
                        if idx == 0
                        else (
                            f"seated={r['seated']} err={r['seat_xy_err_mm']:.1f}mm z={r['min_tip_z_mm']:.1f}mm"
                            if idx == 4
                            else tag
                        )
                    )
                    cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(img, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
                    cols.append(img)
                sheet_rows.append(np.hstack(cols))
            cv2.imwrite(str(OUT / f"sheet_{fixture}_{side}.jpg"), np.vstack(sheet_rows))

    # Summary checks
    by_pair = {}
    for r in rows:
        key = (r["fixture"], r["side"], r["lip"], r["tab_yaw_deg"])
        by_pair.setdefault(key, {})[r["grasp_mm"]] = r

    reversals = {}
    clean_jam_reversals = {}
    for key, pair in sorted(by_pair.items()):
        expected = -12 if key[2] == "near" else 12
        other = 12 if key[2] == "near" else -12
        pair_key = f"{key[0]}_{key[1]}_{key[2]}_yaw{int(key[3])}"
        reversals[pair_key] = bool(
            expected in pair
            and other in pair
            and pair[expected]["seated"]
            and (not pair[other]["seated"])
        )
        clean_jam_reversals[pair_key] = bool(
            reversals[pair_key]
            and pair[other]["jammed"]
            and pair[other]["seat_z_mm"] > 50.0
        )

    summary = dict(
        total_trials=len(rows),
        lifted_count=sum(r["lifted"] for r in rows),
        arrived_count=sum(r["arrived"] for r in rows),
        seated_count=sum(r["seated"] for r in rows),
        max_tab_loc_err_mm=max(r["tab_loc_err_mm"] for r in rows),
        max_nest_loc_err_mm=max(r["nest_loc_err_mm"] for r in rows),
        max_rack_yaw_err_deg=max(r.get("rack_yaw_err_deg", 0.0) for r in rows),
        reversals=reversals,
        clean_jam_reversals=clean_jam_reversals,
        all_reversals_clean=all(reversals.values()) and len(reversals) == 12,
        all_jams_retained=all(clean_jam_reversals.values()) and len(clean_jam_reversals) == 12,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("\n--- TRIAL TABLE ---")
    for r in rows:
        print(
            f"{r['trial']:24s} | tab_err={r['tab_loc_err_mm']:4.2f}mm nest_err={r['nest_loc_err_mm']:4.2f}mm "
            f"rack_yaw={r.get('rack_yaw_err_deg', 0.0):4.2f}deg | "
            f"lift={str(r['lifted']):5s} arr={str(r['arrived']):5s} min_z={r['min_tip_z_mm']:5.1f}mm "
            f"defl={r.get('xy_deflect_mm', 0.0):4.2f}mm rel={str(r['released']):5s} jam={str(r['jammed']):5s} | "
            f"xy_err={r['seat_xy_err_mm']:5.1f}mm z={r['seat_z_mm']:5.1f}mm yaw={r['seat_yaw_err_deg']:4.1f}deg | "
            f"SEATED={r['seated']}"
        )


def main():
    args = parse_args()
    if args.aggregate:
        aggregate()
        return
    if not (args.fixture and args.side and args.lip):
        raise SystemExit("Must pass --fixture, --side, --lip or --aggregate")
    run_worker(args.fixture, args.side, args.lip)


if __name__ == "__main__":
    main()
