"""Matched breakaway pickup with a recording-only far-end camera."""
import argparse
import csv
import json
import math
import os
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

from training.rack_skills import (
    JAW_CLOSED_M, JAW_OPEN_M, execute_carry, execute_place,
    localize_rack_scene, tip_pose, workspace_camera,
)

OUT = Path(__file__).resolve().parent


def run(batch, stop_present, lip):
    from held_offset import held_offset
    from breakaway import execute_breakaway
    from isaaclab.app import AppLauncher

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    app = AppLauncher(
        headless=True,
        enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false",
    ).app
    try:
        from omni.physx import get_physx_interface
        from sim.cameras import aim_workspace
        from sim.rack_scene import PREVIEW_ARM, RackScene, TAB_START, fixed_box
        from sim.scene import PandaTabletopScene
        from sim.wrist_mount import DEFAULT_WRIST

        protocol = json.loads((OUT / "protocol.json").read_text())
        outcome_config = protocol["outcome_camera"]
        width, height = outcome_config["resolution_wh"]
        stride, fps = outcome_config["record_every_ticks"], outcome_config["record_fps"]

        class PickupScene(RackScene):
            def __init__(self):
                self.fixture = protocol["fixture"]
                self.side = protocol["side"]
                self.lip = lip
                self.tab_yaw = 0.
                PandaTabletopScene.__init__(
                    self, width, height, wrist_profile=DEFAULT_WRIST, workspace_profile="front_high_72",
                    arm_start=PREVIEW_ARM, compare_workspace_profile="front_oblique",
                )
                aim_workspace(self.cameras["comparison"], outcome_config["eye_m"], outcome_config["look_at_m"])

            def _spawn_fixture(self):
                super()._spawn_fixture()
                if stop_present:
                    size = np.asarray(protocol["stop_dimensions_mm"]) / 1000
                    face_x = TAB_START[0] - .045 - protocol["stop_gap_mm"] / 1000
                    fixed_box("/World/PickupStop", tuple(size),
                              (face_x - size[0] / 2, TAB_START[1], size[2] / 2),
                              (.14, .57, .16))

        scene = PickupScene()
        rest = scene.robot.data.default_joint_pos.clone()
        publish = get_physx_interface().update_transformations
        cam = workspace_camera(width, height)
        condition = "stop" if stop_present else "free"
        cell = f"{condition}-{lip}"
        offsets = protocol["first_block_order"][cell].copy()
        if batch % 2:
            offsets.reverse()

        def step(cmd):
            scene.step(torch.as_tensor(cmd, dtype=torch.float32, device=scene.robot.device).reshape(1, 9),
                       render=False)

        latest_outcome = None
        latest_input = None
        latest_tick = None

        def observe():
            nonlocal latest_outcome, latest_input, latest_tick
            publish(False, True)
            obs = scene.observe()
            rgb = obs["rgb"]
            latest_outcome = rgb["comparison"]
            latest_tick = obs["step"]
            latest_input = rgb["workspace"], rgb["wrist"], np.asarray(obs["joint_positions"], dtype=np.float32)
            return latest_input

        for offset in offsets:
            trial_id = f"{cell}-r{batch + 1}-g{offset:+d}"
            folder = OUT / "trials" / trial_id
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "receipt.json").exists():
                continue
            scene.reset()
            for _ in range(24):
                scene.step(rest, render=False)
            start = observe()
            receipt = dict(trial=trial_id, repeat=batch + 1, grasp_offset_mm=offset, stop_present=stop_present, lip=lip,
                           outcome_camera=outcome_config, outcome_keyframes={})
            def save_outcome(name):
                path = folder / f"{name}-outcome.png"
                if not cv2.imwrite(str(path), cv2.cvtColor(latest_outcome, cv2.COLOR_RGB2BGR)):
                    raise RuntimeError(f"Could not write {path}")
                receipt["outcome_keyframes"][name] = latest_tick

            save_outcome("start")
            try:
                loc = localize_rack_scene(*start)
            except ValueError as exc:
                receipt.update(error=str(exc))
                for label, frame in zip(("workspace", "wrist"), start[:2]):
                    cv2.imwrite(str(folder / f"start-{label}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                (folder / "receipt.json").write_text(json.dumps(receipt, indent=2))
                print(json.dumps(receipt), flush=True)
                continue

            ruler = loc["nest_xy"]
            u, v = cam.project(np.r_[ruler, 0.012])
            x, y = np.clip(np.rint([u - 235, v - 180]).astype(int), [0, 0], [810, 600])
            codec = cv2.VideoWriter_fourcc(*"mp4v")
            video = cv2.VideoWriter(str(folder / "views.mp4"), codec, fps, (880, 330))
            outcome_video = cv2.VideoWriter(str(folder / "outcome.mp4"), codec, fps, (width, height))
            if not video.isOpened() or not outcome_video.isOpened():
                raise RuntimeError(f"Could not initialize both recording streams in {folder}")
            video_ticks = []
            trace = []
            command = np.full(9, np.nan)
            phase = "start"
            last_video_tick = -1

            def record(obs):
                nonlocal last_video_tick
                ws, wr, q = obs
                tip, _, _ = tip_pose(q)
                trace.append([scene.step_index, phase, *q, *tip, *command])
                tick = scene.step_index
                if obs is not latest_input or tick != latest_tick:
                    raise RuntimeError("Attempted to record frames from different physics ticks")
                if tick % stride == 0 and last_video_tick != tick:
                    last_video_tick = tick
                    views = [cv2.resize(im, (440, 330), interpolation=cv2.INTER_AREA) for im in (ws, wr)]
                    video.write(cv2.cvtColor(np.hstack(views), cv2.COLOR_RGB2BGR))
                    outcome_video.write(cv2.cvtColor(latest_outcome, cv2.COLOR_RGB2BGR))
                    video_ticks.append([len(video_ticks), tick, phase])
                return obs

            def drive(cmd):
                nonlocal command
                command = cmd.copy()
                step(cmd)

            def save(name, obs):
                for label, frame in zip(("workspace", "wrist"), obs[:2]):
                    cv2.imwrite(str(folder / f"{name}-{label}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                crop = obs[0][y:y + 360, x:x + 470]
                cv2.imwrite(str(folder / f"{name}-nest.png"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                # CARRY can repack the same RGB arrays into a new tuple.
                if name != "start" and obs[0] is latest_input[0] and latest_tick == scene.step_index:
                    save_outcome(name)

            def sense():
                obs = record(observe())
                if phase == "place" and "pre-release" not in receipt["outcome_keyframes"]:
                    fingertip_z = tip_pose(obs[2])[0][2]
                    if fingertip_z <= .022 and np.allclose(command[7:], JAW_CLOSED_M):
                        save("pre-release", obs)
                return obs

            record(start)
            save("start", start)
            phase = "grasp"
            grasp = execute_breakaway(
                sense, drive, loc["tab_xyz"], loc["tab_axis"], offset,
                protocol["stroke_mm"], protocol["light_jaw_target_mm"],
            )
            for name in ("light_close", "stroke_end", "clamped"):
                save(name, grasp[name])
            receipt.update(
                measured_stroke_mm=grasp["measured_stroke_mm"],
                lift_gap_mm=grasp["lift_gap_mm"],
                close_gap_mm=grasp["close_gap_mm"],
                stroke_gap_mm=grasp["stroke_gap_mm"],
            )
            save("lift", grasp["obs"])
            receipt["lifted_encoder"] = grasp["lifted"]
            phase = "carry"
            if grasp["lifted"]:
                try:
                    measured = held_offset(grasp["obs"])
                except ValueError as exc:
                    receipt.update(hold_reader_error=str(exc))
                    measured = None
                if measured is not None:
                    receipt["visual_hold_offset_mm"] = measured
                    carry = execute_carry(sense, drive, loc["nest_xy"], loc["rack_axis"], measured)
                    save("arrival", carry["obs"])
                    receipt.update(arrived_encoder=carry["arrived"], arrival_gap_mm=carry["gap_m"] * 1000)
                    try:
                        receipt["arrival_visual_hold_mm"] = held_offset(carry["obs"])
                    except ValueError as exc:
                        receipt["arrival_hold_reader_error"] = str(exc)
                    if carry["arrived"]:
                        phase = "place"
                        placed = execute_place(sense, drive, loc["nest_xy"], loc["rack_axis"], measured)
                        save("descent", placed["lowest_obs"])
                        save("withdrawal", placed["end_obs"])
                        phase = "settle"
                        jaw = JAW_OPEN_M if placed["released"] else JAW_CLOSED_M
                        hold = np.r_[placed["end_obs"][2][:7], jaw, jaw]
                        for tick in range(45):
                            drive(hold)
                            if scene.step_index % stride == 0:
                                sense()
                        final = sense()
                        save("settled", final)
                        receipt.update(released=placed["released"], executor_jam=placed["jammed"],
                                       descent_tip_z_mm=1000 * placed["min_tip_z_m"],
                                       final_tip_z_mm=1000 * tip_pose(final[2])[0][2])
            video.release()
            outcome_video.release()
            with (folder / "video-ticks.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["frame", "physics_tick", "phase"])
                writer.writerows(video_ticks)
            receipt["video_frame_count"] = len(video_ticks)
            receipt["observed_pickup_axis_deg"] = math.degrees(math.atan2(loc["tab_axis"][1], loc["tab_axis"][0]))
            receipt["observed_pickup_xy_mm"] = (loc["tab_xyz"][:2] * 1000).tolist()
            with (folder / "encoders.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["tick", "phase", *[f"joint_{i}" for i in range(9)], "tip_x", "tip_y", "tip_z",
                                 *[f"command_{i}" for i in range(9)]])
                writer.writerows(trace)
            (folder / "receipt.json").write_text(json.dumps(receipt, indent=2))
            print(json.dumps(receipt), flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=int)
    parser.add_argument("condition", choices=["free", "stop"])
    parser.add_argument("lip", choices=["near", "far"])
    args = parser.parse_args()
    run(args.batch, args.condition == "stop", args.lip)
