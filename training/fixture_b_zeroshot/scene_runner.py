"""Run matched sensory capture and branch execution in isolated Isaac workers."""
import argparse
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import math
import os
import sys
import time
import traceback

import cv2
import numpy as np
import torch

from training.breakaway_hold_repair_v2.arrival_depth import estimate_depth
from training.fixture_seat_evaluation.terminal import SeatGeometry, score_terminal
from training.rack_skills import (
    JAW_CLOSED_M, JAW_OPEN_M, execute_carry, execute_place, finger_gap_m, localize_rack_scene,
    tip_pose, workspace_camera,
)
from training.world_model.dataset import WRIST_HAND_CROP_FRAC

from .common import (
    OUT, START_FILES, atomic_write, load_local, receipt_files, seal, verify_decisions, verify_start, write,
)
from .protocol import verify_precommit

PARK = (.78, .29, .12)


def read_seat_fixture_b(stage, *, bounds_out=None):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)
    names = ("Seat", "EndStopFar", "EndStopNear", "GuideFarL", "GuideNearL", "GuideFarR", "GuideNearR")
    bounds = {}
    for name in names:
        path = f"/World/Fixture/{name}"
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            bounds[path] = "missing"
            continue
        extent = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        bounds[path] = [list(extent.GetMin()), list(extent.GetMax())]
    if bounds_out is not None:
        bounds_out.update(bounds)
    return seat_from_b_bounds(bounds)


def seat_from_b_bounds(bounds):
    """Derive the opening from the collision prim bounds recorded by USD."""
    if any(isinstance(b, str) or not np.isfinite(b).all() or not np.all(np.greater(b[1], b[0]))
           for b in bounds.values()):
        raise ValueError(f"Invalid Fixture B USD prim bounds: {bounds}")
    seat, far, near, far_l, near_l, far_r, near_r = bounds.values()
    lo, hi = seat
    lower = (max(lo[0], far[1][0]), max(lo[1], far_l[1][1], near_l[1][1]))
    upper = (min(hi[0], near[0][0]), min(hi[1], far_r[0][1], near_r[0][1]))
    result = SeatGeometry(hi[2], lower, upper)
    if not np.isclose(result.floor_z_m, .009, rtol=0, atol=1e-5) or not np.allclose(
        np.subtract(upper, lower), (.094, .028), rtol=0, atol=2e-5
    ):
        raise ValueError(f"Fixture B has {result}; exact USD prim bounds: {bounds}")
    return result


def png(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save {path}")


def nest_crop(rgb, goal):
    """Use the archived calibrated goal-centered RGB plane and output size."""
    h, w = rgb.shape[:2]
    camera = workspace_camera(w, h)
    center = np.array(goal[:2])
    c, s = np.cos(goal[2]), np.sin(goal[2])
    footprint = np.array([[-.080, -.052], [.080, -.052], [.080, .052], [-.080, .052]])
    source = np.array([camera.project(np.r_[xy, .0085])
                       for xy in footprint @ np.array([[c, s], [-s, c]]) + center], np.float32)
    target = np.array([[0, 0], [383, 0], [383, 255], [0, 255]], np.float32)
    return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(source, target), (384, 256))


def tab_top_y(rgb):
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = [round(f * n) for f, n in zip(WRIST_HAND_CROP_FRAC, (w, h, w, h), strict=True)]
    hsv = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2HSV)
    hits = np.flatnonzero(np.any(cv2.inRange(hsv, (12, 60, 85), (20, 255, 255)), axis=1))
    return int(y0 + hits[0]) if len(hits) else None


class FixtureBRunner:
    def __init__(self, manifest, job):
        import isaaclab.sim as sim_utils
        from omni.physx import get_physx_interface
        from sim.cameras import aim_workspace
        from sim.rack_scene import PREVIEW_ARM, RackScene, TAB_SIZE, TAB_START
        from sim.scene import PandaTabletopScene, material
        from sim.wrist_mount import DEFAULT_WRIST

        self.cfg, self.capture = manifest["breakaway"], manifest["capture"]
        self.job = job
        self.goal = job["carry_goal_pose"]
        dx, dy, deg = job["reset_jitter"]
        self.xyz = np.asarray(TAB_START) + [dx / 1000, dy / 1000, 0.]
        self.yaw = math.radians(deg)
        xyz, yaw = self.xyz, self.yaw
        gap, side, lip = (job[k] for k in ("stop_gap_mm", "side", "lip"))
        if side == "left" and (gap is not None or job["pickup_condition"] != "free"):
            raise ValueError("Fixture B left side requires free pickup")
        dims = np.asarray(self.cfg["stop_dimensions_mm"]) / 1000

        class Scene(RackScene):
            def __init__(self, fixture, side, lip, tab_yaw):
                self.fixture, self.side, self.lip, self.tab_yaw = fixture, side, lip, tab_yaw
                PandaTabletopScene.__init__(self, *manifest["capture"]["raw_rgb_wh"],
                    wrist_profile=DEFAULT_WRIST, workspace_profile=manifest["capture"]["workspace_profile"],
                    arm_start=PREVIEW_ARM, compare_workspace_profile="front_oblique")

            def _spawn_fixture(self):
                super()._spawn_fixture()
                if gap is None:
                    return
                axis = np.array([math.cos(yaw), math.sin(yaw)])
                xy = xyz[:2] - axis * (TAB_SIZE[0] / 2 + gap / 1000 + dims[0] / 2)
                block = sim_utils.CuboidCfg(size=tuple(dims), visual_material=material((.14, .57, .16)),
                    collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.))
                block.func("/World/PickupStop", block, translation=(*xy, dims[2] / 2),
                           orientation=(math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)))

        self.scene = Scene(fixture="B", side=side, lip=lip, tab_yaw=0.)
        aim_workspace(self.scene.cameras["comparison"], self.capture["outcome_eye_m"][side],
                      self.capture["outcome_aim_m"][side])
        self.rest = self.scene.robot.data.default_joint_pos.clone()
        self.publish = get_physx_interface().update_transformations
        self.write_pose = load_local("fixture_b_pose", "outputs/full-pool-collection-v2/adjustable.py").write_pose
        self.breakaway = load_local("fixture_b_breakaway", "outputs/mini-pilot-v2/breakaway.py").execute_breakaway
        self.held_offset = load_local("fixture_b_hold", "outputs/mini-pilot-v2/held_offset.py").held_offset
        self.write_pose(self.scene.payload, PARK)
        for _ in range(self.capture["startup_physics_ticks"]):
            self.scene.step(self.rest, render=False)
        self.warm(self.capture["startup_render_frames"])

    def warm(self, frames):
        self.publish(False, True)
        for _ in range(frames):
            self.scene.sim.render()

    def observe(self):
        self.publish(False, True)
        state = self.scene.observe()
        return state["rgb"], np.asarray(state["joint_positions"], dtype=np.float32)

    def reset(self):
        self.scene.reset()
        self.write_pose(self.scene.payload, PARK)
        for _ in range(self.cfg["kinematic_settle_ticks"]):
            self.scene.step(self.rest, render=False)
        self.write_pose(self.scene.payload, self.xyz, self.yaw)
        for _ in range(self.cfg["settle_ticks"]):
            self.scene.step(self.rest, render=False)
        self.warm(self.capture["reset_render_frames"])
        return self.observe()

    def capture_start(self, folder):
        bounds = {}
        seat = read_seat_fixture_b(self.scene.sim.get_initial_stage(), bounds_out=bounds)
        rgb, q = self.reset()
        folder.mkdir(parents=True)
        for view in ("workspace", "wrist"):
            png(folder / f"start-{view}.png", rgb[view])
        png(folder / "prepickup-nest-crop.png", nest_crop(rgb["workspace"], self.goal))
        np.savez(folder / "encoders.npz", q_start=q, tip_start=tip_pose(q)[0].astype(np.float32))
        geometry = OUT / "audit/capture-geometry"
        geometry.mkdir(parents=True, exist_ok=True)
        ident = self.job["scene_id"]
        write(geometry / f"{ident}.json", dict(seat_geometry=asdict(seat), usd_prim_bounds=bounds))
        atomic_write(folder / "receipt.json", seal(folder, START_FILES))

    def execute(self, command, start, decision_hash):
        ident = self.job["scene_id"]
        tid = self.job["branches"][str(command)]
        started = time.time_ns()
        attempt = OUT / "audit/attempts" / tid
        trial, score, audit = [OUT / channel / tid for channel in ("trials", "scoring", "audit/trials")]
        for path in (attempt, trial, score, audit):
            path.mkdir(parents=True)
        rgb, q0 = self.reset()
        with np.load(start / "encoders.npz", allow_pickle=False) as enc:
            initial = {k: enc[k] for k in ("q_start", "tip_start")}
        delta = float(np.max(np.abs(q0 - initial["q_start"])))
        if delta != 0.:
            raise ValueError(f"{tid}: max_start_joint_delta is {delta:.9g}, expected 0")
        meta = dict(trial_id=tid, lifted=False, arrived=False, max_start_joint_delta=delta,
                    start_tab_rgb_delta_mm=None, held_offset=None, top_y=None, depth_mm=None)
        history = [q0]

        def step(cmd):
            target = torch.as_tensor(cmd, dtype=torch.float32, device=self.rest.device).reshape(1, 9)
            self.scene.step(target, render=False)
            history.append(self.scene.robot.data.joint_pos[0].detach().cpu().numpy().copy())

        def sense():
            return None, None, history[-1]

        try:
            loc = localize_rack_scene(rgb["workspace"], rgb["wrist"], q0)
            references = [cv2.cvtColor(cv2.imread(str(start / f"start-{view}.png")), cv2.COLOR_BGR2RGB)
                          for view in ("workspace", "wrist")]
            ref = localize_rack_scene(*references, initial["q_start"])
            meta["start_tab_rgb_delta_mm"] = float(1000 * np.linalg.norm(loc["tab_xyz"] - ref["tab_xyz"]))
            grasp = self.breakaway(sense, step, loc["tab_xyz"], loc["tab_axis"], command,
                                   self.cfg["stroke_mm"], self.cfg["light_jaw_target_mm"])
            meta["lifted"] = bool(grasp["lifted"])
        except ValueError as error:
            meta["pickup_error"] = str(error)
        lift, q_lift = self.observe()
        png(trial / "lift-wrist.png", lift["wrist"])
        if meta["lifted"]:
            try:
                correction = self.held_offset((lift["workspace"], lift["wrist"], q_lift))
                carry = execute_carry(sense, step, loc["nest_xy"], loc["rack_axis"], correction)
                meta["arrived"] = bool(carry["arrived"])
            except ValueError as error:
                meta["carry_error"] = str(error)
        while len(history) < 4:
            step(self.rest[0])
        arrival, qa = self.observe()
        if not np.array_equal(qa, history[-1]):
            raise ValueError(f"{tid}: arrival RGB and encoder history are misaligned")
        for view in ("workspace", "wrist"):
            png(trial / f"arrival-{view}.png", arrival[view])
        np.savez(trial / "encoders.npz", **initial, q_lift=q_lift,
                 tip_lift=tip_pose(q_lift)[0].astype(np.float32),
                 q_arrival_hist=np.stack(history[-4:]), tip_arrival=tip_pose(qa)[0].astype(np.float32))
        write(trial / "record.json", dict(trial_id=tid, scene_group=ident, grasp_offset_mm=command,
                                        carry_goal_pose=self.goal))
        settle = qa
        if meta["arrived"]:
            placed = execute_place(sense, step, loc["nest_xy"], loc["rack_axis"], correction)
            jaw = JAW_OPEN_M if placed["released"] else JAW_CLOSED_M
            settle = np.r_[placed["end_obs"][2][:7], jaw, jaw]
        else:
            # The archived path skips PLACE on transport failure. Retract at actual XY
            # if the arm is below withdrawal height, without advancing toward the fixture.
            from training.rack_skills import _move_tip
            tip, _, yaw = tip_pose(qa)
            if tip[2] < .110:
                end = _move_tip(sense, step, np.r_[tip[:2], .115], yaw, JAW_CLOSED_M,
                                ticks=95, max_dq=.080, tol_xyz=.005)["obs"][2]
                settle = np.r_[end[:7], JAW_CLOSED_M, JAW_CLOSED_M]
        withdrawn_tick = self.scene.step_index
        for _ in range(self.cfg["withdrawal_settle_ticks"]):
            step(settle)
        final, _ = self.observe()
        png(score / "settled-workspace.png", final["workspace"])
        png(score / "settled-outcome.png", final["comparison"])
        # Evaluator-only. Motion for this branch is complete.
        bounds = {}
        seat = read_seat_fixture_b(self.scene.sim.get_initial_stage(), bounds_out=bounds)
        state = self.scene.payload.data.root_link_state_w[0].detach().cpu().numpy()
        joints = self.scene.robot.data.joint_pos[0].detach().cpu().numpy()
        verdict = score_terminal(state, seat, tip_z_m=float(tip_pose(joints)[0][2]),
                                 finger_gap_m=finger_gap_m(joints))
        terminal_tick = self.scene.step_index
        write(audit / "ground-truth.json", dict(verdict=verdict, seat_geometry=asdict(seat),
              usd_prim_bounds=bounds, terminal_joints=joints.tolist(), terminal_tick=terminal_tick,
              decision_seal_sha256=decision_hash))
        if meta["arrived"]:
            meta["top_y"] = tab_top_y(arrival["wrist"])
            try:
                meta["held_offset"] = self.held_offset((arrival["workspace"], arrival["wrist"], qa))
                depth = estimate_depth(arrival["wrist"], qa)
                meta["depth_mm"] = depth["depth_mm"] if depth else None
            except ValueError as error:
                meta["arrival_diagnostic_error"] = str(error)
        meta["settle_ticks"] = terminal_tick - withdrawn_tick
        meta["withdrawn_tick"] = withdrawn_tick
        write(audit / "outcomes.json", meta)
        atomic_write(attempt / "receipt.json", dict(scene_id=ident, trial_id=tid, command_mm=command,
                     started_ns=started, decision_seal_sha256=decision_hash,
                     files_sha256=seal(OUT, receipt_files(tid))))


def run(index, phase):
    manifest = verify_precommit()
    job = manifest["scenes"][index]
    ident = job["scene_id"]
    if phase == "execute":
        decision_hash, decisions = verify_decisions(manifest)
        for scene in manifest["scenes"]:
            verify_start(scene["scene_id"])
        if set(decisions["scenes"]) != {j["scene_id"] for j in manifest["scenes"]}:
            raise ValueError("Sealed choices do not cover every scene")
        start = OUT / "starts" / ident
    elif (OUT / "decisions-issued.json").exists():
        raise ValueError("Capture gate closed after decision issuance")
    with ExitStack() as stack:
        for slot in range(2):
            lock = stack.enter_context((OUT / f".isaac-{slot}.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            break
        else:
            raise RuntimeError("Both Isaac slots are occupied")
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        from isaaclab.app import AppLauncher
        launcher = AppLauncher(headless=True, enable_cameras=True,
                               kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false")
        runner = FixtureBRunner(manifest, job)
        if phase == "capture":
            runner.capture_start(OUT / "starts" / ident)
        else:
            for command in job["order"]:
                runner.execute(command, start, decision_hash)
        print(f"{phase} complete for {ident}", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        # Keep the slot lock held through actual process exit.
        os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("capture", "execute"))
    parser.add_argument("index", type=int)
    args = parser.parse_args()
    try:
        run(args.index, args.phase)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
