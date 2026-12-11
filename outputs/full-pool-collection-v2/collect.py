"""Collect randomized warm sessions with the frozen v2 motor executors."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import traceback

import cv2
import numpy as np
import torch

from adjustable import AdjustableA, write_pose

CODE = Path(__file__).resolve().parent
sys.path.insert(1, str(CODE.parent / "mini-pilot-v2"))
from breakaway import execute_breakaway
from held_offset import held_offset
from training.rack_skills import (
    JAW_CLOSED_M, JAW_OPEN_M, _largest_box, _triangulate, _world_box,
    execute_carry, execute_grasp, execute_place, localize_rack_scene,
    tip_pose, workspace_camera, wrist_camera,
)

WIDTH, HEIGHT = 1280, 960


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def png(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not save {path}")


def table_tab_pose(workspace, wrist, q):
    """The tab part of frozen rack localization, with no rack requirement."""
    camera = workspace_camera(WIDTH, HEIGHT)
    hand = wrist_camera(camera, q)
    orange_low, orange_high = (12, 60, 85), (20, 255, 255)
    a, _ = _largest_box(workspace, orange_low, orange_high, "tab_ws")
    b, _ = _largest_box(wrist, orange_low, orange_high, "tab_wrist")
    xyz, error = _triangulate(camera, a, hand, b)
    if error > .015 or not np.isfinite(xyz).all():
        raise ValueError(f"Inconsistent stereo tab triangulation ({error:.4f} m)")
    _, axis = _world_box(camera, workspace, orange_low, orange_high, xyz[2], "tab_ws")
    return xyz, axis


def nest_crop(rgb, goal):
    """Project a fixed public-goal-centered surface window into workspace RGB."""
    center = np.array(goal[:2])
    cos, sin = np.cos(goal[2]), np.sin(goal[2])
    rot = np.array([[cos, -sin], [sin, cos]])
    footprint = np.array([[-.080, -.052], [.080, -.052], [.080, .052], [-.080, .052]])
    camera = workspace_camera(WIDTH, HEIGHT)
    source = np.array([camera.project(np.r_[point, .0085]) for point in footprint @ rot.T + center], np.float32)
    target = np.array([[0, 0], [383, 0], [383, 255], [0, 255]], np.float32)
    warp = cv2.getPerspectiveTransform(source, target)
    return cv2.warpPerspective(rgb, warp, (384, 256))


def check_start():
    from isaaclab.app import AppLauncher
    return AppLauncher(headless=True, enable_cameras=True,
                       kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false").app


def run(out, session_id, limit):
    manifest = json.loads((out / "manifest.json").read_text())
    session = next(row for row in json.loads((out / "audit/jobs.json").read_text())
                   if row["session_id"] == session_id)
    jobs = session["jobs"]
    rack = manifest["collection_mode"] != "a"
    if rack and len({job["side"] for job in jobs}) != 1:
        raise ValueError("Each rack session has one fixed far-end camera")
    import hashlib
    for relative, expected in (manifest["skill_sha256"] | manifest["collection_sha256"]).items():
        path = CODE.parent.parent / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Frozen source changed: {relative}")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    app = check_start()
    from isaaclab.assets import RigidObject, RigidObjectCfg
    import isaaclab.sim as sim_utils
    import omni.usd
    from omni.physx import get_physx_interface
    from pxr import Gf, UsdGeom
    from sim.cameras import aim_workspace
    from sim.rack_scene import PREVIEW_ARM, RackScene, TAB_SIZE, TAB_START
    from sim.scene import PandaTabletopScene, material
    from sim.wrist_mount import DEFAULT_WRIST

    scene_job = jobs[0]
    cfg = manifest["breakaway"]
    capture = manifest["capture"]

    class PilotScene(RackScene):
        def __init__(self):
            self.fixture = "A"
            self.side = scene_job["side"]
            self.lip = "near"
            self.tab_yaw = 0.0
            self.pickup_stop = None
            PandaTabletopScene.__init__(
                self, WIDTH, HEIGHT, wrist_profile=DEFAULT_WRIST, workspace_profile="front_high_72",
                arm_start=PREVIEW_ARM, compare_workspace_profile="front_oblique" if rack else None,
            )
            if rack:
                camera = manifest["capture"]
                aim_workspace(self.cameras["comparison"],
                              camera["outcome_eye_m"][self.side], camera["outcome_aim_m"][self.side])

        def _spawn_fixture(self):
            if rack:
                super()._spawn_fixture()
                self.adjustable = AdjustableA(self, RigidObject, RigidObjectCfg, sim_utils,
                                              self.sim.get_initial_stage(), UsdGeom)
                return
            stop = RigidObjectCfg(
                prim_path="/World/PickupStop",
                spawn=sim_utils.CuboidCfg(
                    size=tuple(np.array(cfg["stop_dimensions_mm"]) / 1000),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True, disable_gravity=True),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
                    mass_props=sim_utils.MassPropertiesCfg(mass=.1),
                    visible=False,
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(2., 0., .006)),
            )
            self.pickup_stop = RigidObject(stop)
            # The visual follows the issued reset transform without relying on
            # PhysX-to-USD publication for a kinematic body.
            stage = omni.usd.get_context().get_stage()
            visual = UsdGeom.Xform.Define(stage, "/World/PickupStopVisual")
            self.stop_translate = visual.AddTranslateOp()
            self.stop_yaw = visual.AddRotateZOp()
            self.stop_translate.Set(Gf.Vec3d(2., 0., .006))
            appearance = sim_utils.CuboidCfg(size=stop.spawn.size, visual_material=material((.14, .57, .16)))
            appearance.func("/World/PickupStopVisual/Block", appearance)

    scene = PilotScene()
    publish = get_physx_interface().update_transformations
    device = scene.robot.device
    rest = scene.robot.data.default_joint_pos.clone()

    def reset(job):
        dx, dy, deg = job["reset_jitter"]
        yaw = math.radians(deg)
        xyz = np.asarray(TAB_START) + np.array([dx, dy, 0.]) / 1000
        scene.reset()
        stop_gap = job.get("stop_gap_mm")
        if rack:
            scene.adjustable.move(job["lip_x_mm"], job["guide_abs_x_mm"])
        if scene.pickup_stop is not None:
            # Flush kinematic placement before the tab enters the pickup zone.
            write_pose(scene.payload, (.78, .29, .12), 0.)
            if stop_gap is None:
                stop_xyz, stop_yaw = (2., 0., .006), 0.
            else:
                stop_size = np.asarray(cfg["stop_dimensions_mm"]) / 1000
                axis = np.array([math.cos(yaw), math.sin(yaw)])
                setback = TAB_SIZE[0]/2 + stop_gap/1000 + stop_size[0]/2
                stop_xy = xyz[:2] - setback * axis
                stop_xyz, stop_yaw = (*stop_xy, stop_size[2]/2), yaw
            write_pose(scene.pickup_stop, stop_xyz, stop_yaw, reset_velocity=False)
            scene.stop_translate.Set(Gf.Vec3d(*map(float, stop_xyz)))
            scene.stop_yaw.Set(math.degrees(stop_yaw))
            for _ in range(cfg["kinematic_settle_ticks"]):
                scene.step(rest, render=False)
        write_pose(scene.payload, xyz, yaw)
        for _ in range(cfg["settle_ticks"]):
            scene.step(rest, render=False)

    def camera_observe():
        publish(False, True)
        state = scene.observe()
        return state["rgb"], np.array(state["joint_positions"], dtype=np.float32)

    def warm_rgb(frames):
        publish(False, True)
        for _ in range(frames):
            scene.sim.render()

    # PhysX can ignore the first kinematic relocation before its first step.
    # Advance the default scene before issuing any recorded placement commands.
    startup_ticks = capture["startup_physics_ticks"]
    for _ in range(startup_ticks):
        scene.step(rest, render=False)
    warm_rgb(capture["startup_render_frames"])
    for job in (jobs[:limit] if limit else jobs):
        folder = out / "trials" / job["trial_id"]
        audit_dir = out / "audit" / "trials" / job["trial_id"]
        if (folder / "record.json").exists():
            continue
        folder.mkdir(parents=True, exist_ok=True)
        audit_dir.mkdir(parents=True, exist_ok=True)
        write_json(audit_dir / "attempt-start.json", {"trial_id": job["trial_id"], "session_id": session_id})
        reset(job)
        warm_rgb(capture["reset_render_frames"])

        trajectory = {}
        command = np.full(9, np.nan)
        phase = "start"
        cached_contact = {}
        raw, q0 = camera_observe()
        goal = np.array(job["carry_goal_pose"])
        trajectory[scene.step_index] = q0
        offset = job["grasp_offset_mm"]
        audit = dict(job, session_id=session_id, start_tick=scene.step_index,
                     startup_physics_ticks=startup_ticks)
        record = dict(trial_id=job["trial_id"], carry_goal_pose=job["carry_goal_pose"], arrived_encoder=False)
        if rack:
            record["matched_hold_group"] = job["group"]
            png(folder / "prepickup-nest-crop.png", nest_crop(raw["workspace"], goal))
        else:
            record.update(session_group=job["group"], grasp_offset_mm=offset, lifted_encoder=False)
            for name in ("workspace", "wrist"):
                png(folder / f"start-{name}.png", raw[name])

        def step(cmd):
            nonlocal command
            command = np.asarray(cmd).copy()
            scene.step(torch.as_tensor(cmd, dtype=torch.float32, device=device).reshape(1, 9), render=False)
            trajectory[scene.step_index] = scene.robot.data.joint_pos[0].detach().cpu().numpy().copy()

        def sense():
            tick = scene.step_index
            q = trajectory[tick]
            if not rack and phase == "breakaway" and np.allclose(command[7:], cfg["light_jaw_target_mm"]/1000):
                if tick not in cached_contact:
                    rgb, _ = camera_observe()
                    cached_contact[tick] = (rgb["workspace"], rgb["wrist"], q)
                return cached_contact[tick]
            # Frozen skills use only obs[2] while servoing. Explicit phase captures provide RGB.
            return None, None, q

        try:
            if rack:
                loc = localize_rack_scene(raw["workspace"], raw["wrist"], q0)
                tab, axis = loc["tab_xyz"], loc["tab_axis"]
                dest_xy, dest_axis = loc["nest_xy"], loc["rack_axis"]
            else:
                tab, axis = table_tab_pose(raw["workspace"], raw["wrist"], q0)
                dest_xy, dest_axis = goal[:2], np.array([np.cos(goal[2]), np.sin(goal[2])])
            audit["observed_pickup_axis"] = [float(v) for v in axis]
            phase = "grasp" if rack else "breakaway"
            if rack:
                grasp = execute_grasp(sense, step, tab, axis, offset)
            else:
                grasp = execute_breakaway(sense, step, tab, axis, offset, cfg["stroke_mm"], cfg["light_jaw_target_mm"])
            lift_rgb, q_lift = camera_observe()
            audit.update(lift_tick=scene.step_index, lifted_encoder=bool(grasp["lifted"]))
            if not rack:
                for checkpoint in ("light_close", "stroke_end"):
                    frame, _, q = grasp[checkpoint]
                    if frame is None:
                        raise RuntimeError(f"Missing {checkpoint} contact RGB")
                    png(audit_dir / f"{checkpoint.replace('_','-')}-workspace.png", frame)
                    audit[checkpoint+"_tip_xyz"] = [float(v) for v in tip_pose(q)[0]]
                np.savez_compressed(audit_dir / "motion-encoders.npz",
                                    light_close=grasp["light_close"][2], stroke_end=grasp["stroke_end"][2])
                audit["measured_stroke_mm"] = grasp["measured_stroke_mm"]
        except ValueError as error:
            # Preserve the failed trial and all required files. Flags identify invalid stages.
            audit["localization_error"] = str(error)
            lift_rgb, q_lift = raw, q0
            grasp = {"lifted": False}
            audit.update(lift_tick=scene.step_index, lifted_encoder=False)

        if not rack:
            record["lifted_encoder"] = bool(grasp["lifted"])
            png(folder / "lift-wrist.png", lift_rgb["wrist"])
        if grasp["lifted"]:
            try:
                correction = held_offset((lift_rgb["workspace"], lift_rgb["wrist"], q_lift))
            except ValueError as error:
                audit["hold_reader_error"] = str(error)
            else:
                # Numeric wrist centering stays inside the motor executor.
                if rack:
                    audit["lift_rgb_hold_center_mm"] = float(correction)
                carry = execute_carry(sense, step, dest_xy, dest_axis, correction)
                record["arrived_encoder"] = carry["arrived"]

        arrival_rgb, q_arrival = camera_observe()
        at = scene.step_index
        history_ticks = list(range(at - 3, at + 1))
        if any(tick not in trajectory for tick in history_ticks):
            # A failed start can have no executed skill. Record four actual rest ticks.
            for _ in range(4):
                step(rest[0].detach().cpu().numpy())
            at = scene.step_index
            history_ticks = list(range(at - 3, at + 1))
            arrival_rgb, q_arrival = camera_observe()
        hist = np.array([trajectory[tick] for tick in history_ticks], dtype=np.float32)
        if not np.array_equal(q_arrival, hist[-1]):
            raise RuntimeError("Arrival RGB and final history tick differ")
        audit["arrival_hist_ticks"] = history_ticks
        audit["arrival_capture_tick"] = at
        if rack and record["arrived_encoder"]:
            try:
                audit["arrival_rgb_hold_center_mm"] = float(
                    held_offset((arrival_rgb["workspace"], arrival_rgb["wrist"], q_arrival)))
            except ValueError as error:
                audit["arrival_hold_reader_error"] = str(error)
        if rack:
            # The full workspace view is saved at arrival. The separate far-end camera
            # is used only after placement and withdrawal, in the scoring channel.
            audit["place_start_tick"] = at
        for name in ("workspace", "wrist"):
            png(folder / f"arrival-{name}.png", arrival_rgb[name])
        arrays = {"q_arrival_hist": hist, "tip_arrival": tip_pose(q_arrival)[0].astype(np.float32)}
        if not rack:
            arrays.update(q_start=q0, q_lift=q_lift, tip_start=tip_pose(q0)[0].astype(np.float32),
                          tip_lift=tip_pose(q_lift)[0].astype(np.float32))
        np.savez_compressed(folder / "encoders.npz", **arrays)

        if rack:
            audit["place_executed"] = bool(record["arrived_encoder"])
            if record["arrived_encoder"]:
                placed = execute_place(sense, step, dest_xy, dest_axis, correction)
                audit["executor_release"] = placed["released"]
                end = placed["end_obs"][2]
                audit["withdrawal_end_tick"] = scene.step_index
                audit["withdrawal_tip_z_m"] = float(tip_pose(end)[0][2])
                audit["descent_min_tip_z_m"] = placed["min_tip_z_m"]
                audit["executor_stalled"] = placed["stalled"]
                jaw = JAW_OPEN_M if placed["released"] else JAW_CLOSED_M
                settle_cmd = np.r_[end[:7], jaw, jaw]
            else:
                settle_cmd = q_arrival
            audit["settle_start_tick"] = scene.step_index
            for _ in range(cfg["withdrawal_settle_ticks"]):
                step(settle_cmd)
            settled, _ = camera_observe()
            score_dir = out / "scoring" / job["trial_id"]
            score_dir.mkdir(parents=True, exist_ok=True)
            png(score_dir / "settled-workspace.png", settled["workspace"])
            png(score_dir / "settled-outcome.png", settled["comparison"])
            audit["settled_tick"] = scene.step_index
        write_json(audit_dir / "audit_meta.json", audit)
        write_json(folder / "record.json", record)
        print(json.dumps(dict(record, session_id=session_id, stage_ticks=scene.step_index)), flush=True)

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("session_id")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    try:
        run(args.output, args.session_id, args.limit)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
