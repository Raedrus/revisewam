"""Run one fresh Isaac process for a precommitted reset block."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import sys
import traceback

import cv2
import numpy as np
import torch

from .adapter import AdjustableA, GuideReversalA, write_pose
from .protocol import digest, load_stage, read, seal, verify, write

from collect import HEIGHT, WIDTH, check_start, nest_crop, png
from held_offset import held_offset
from training.rack_skills import (
    JAW_CLOSED_M, JAW_OPEN_M, execute_carry, execute_grasp, execute_place, localize_rack_scene, tip_pose,
)


def channels(folder, tid, smoke):
    if smoke:
        return {"capture": folder / "captures" / tid}
    return {"public": folder / "trials" / tid, "audit": folder / "audit/trials" / tid,
            "terminal": folder / "scoring" / tid}


def begin_attempt(folder, session, job, smoke):
    tid = job["trial_id"]
    paths = channels(folder, tid, smoke)
    lineage = folder / "audit/attempts" / tid
    lineage.mkdir(parents=True, exist_ok=True)
    receipt_path = lineage / "receipt.json"
    if receipt_path.is_file():
        receipt = read(receipt_path)
        if (receipt["trial_id"], receipt["session_id"], receipt["manifest_sha256"]) != (
            tid, session, digest(folder / "manifest.sha256.json")
        ):
            raise ValueError(f"Completed receipt identity differs from the manifest for {tid}")
        verify(folder, receipt["files_sha256"])
        return None
    attempts = sorted(p for p in lineage.iterdir() if p.is_dir())
    previous = attempts[-1] if attempts else None
    if any(path.exists() for path in paths.values()):
        if previous is None:
            raise ValueError(f"Untracked partial output for {tid}")
        for name, path in paths.items():
            if path.exists():
                path.rename(previous / f"partial-{name}")
    attempt = lineage / f"{len(attempts) + 1:03d}"
    attempt.mkdir()
    write(attempt / "start.json", dict(trial_id=tid, session_id=session, pid=os.getpid(),
                                      retries=previous.name if previous else None))
    for path in paths.values():
        path.mkdir(parents=True)
    return attempt, paths


def finish_attempt(folder, session, job, attempt, paths):
    files = [str(path.relative_to(folder)) for directory in paths.values()
             for path in sorted(directory.iterdir())]
    write(attempt / "complete.json", dict(files=files))
    temporary = attempt / "receipt.tmp"
    write(temporary, dict(trial_id=job["trial_id"], session_id=session, completed_attempt=attempt.name,
                          manifest_sha256=digest(folder / "manifest.sha256.json"),
                          files_sha256=seal(folder, files)))
    temporary.replace(attempt.parent / "receipt.json")


class RackRunner:
    def __init__(self, manifest):
        from isaaclab.assets import RigidObject, RigidObjectCfg
        import isaaclab.sim as sim_utils
        from omni.physx import get_physx_interface
        from pxr import UsdGeom
        from sim.cameras import aim_workspace
        from sim.rack_scene import PREVIEW_ARM, RackScene
        from sim.scene import PandaTabletopScene
        from sim.wrist_mount import DEFAULT_WRIST

        self.capture = manifest["capture"]
        self.config = manifest["breakaway"]
        capture = self.capture

        class FixtureScene(RackScene):
            def __init__(self):
                self.fixture = "A"
                self.side = "right"
                self.lip = "near"
                self.tab_yaw = 0.0
                PandaTabletopScene.__init__(self, WIDTH, HEIGHT, wrist_profile=DEFAULT_WRIST,
                                            workspace_profile=capture["workspace_profile"],
                                            arm_start=PREVIEW_ARM, compare_workspace_profile="front_oblique")
                aim_workspace(self.cameras["comparison"], capture["outcome_eye_m"][self.side],
                              capture["outcome_aim_m"][self.side])

            def _spawn_fixture(self):
                super()._spawn_fixture()
                self.adjustable = GuideReversalA(self, RigidObject, RigidObjectCfg, sim_utils,
                                                 self.sim.get_initial_stage(), UsdGeom)

        self.scene = FixtureScene()
        self.rest = self.scene.robot.data.default_joint_pos.clone()
        self.device = self.scene.robot.device
        self.publish = get_physx_interface().update_transformations
        for _ in range(capture["startup_physics_ticks"]):
            self.scene.step(self.rest, render=False)
        self.warm(capture["startup_render_frames"])

    def warm(self, frames):
        self.publish(False, True)
        for _ in range(frames):
            self.scene.sim.render()

    def observe(self):
        self.publish(False, True)
        state = self.scene.observe()
        return state["rgb"], np.asarray(state["joint_positions"], dtype=np.float32)

    def reset(self, job, *, symmetric_reference=False):
        from sim.rack_scene import TAB_START

        dx, dy, deg = job["reset_jitter"]
        xyz = np.asarray(TAB_START) + np.array([dx, dy, 0.0]) / 1000
        self.scene.reset()
        lip, negative, positive = (job[name] for name in
                                  ("lip_x_mm", "negative_guide_abs_mm", "positive_guide_abs_mm"))
        if symmetric_reference:
            if negative != positive:
                raise ValueError("Symmetric reference requires equal guide magnitudes")
            AdjustableA.move(self.scene.adjustable, lip, negative)
            commanded = None
        else:
            commanded = self.scene.adjustable.move(lip, negative, positive)
        write_pose(self.scene.payload, xyz, math.radians(deg))
        for _ in range(self.config["settle_ticks"]):
            self.scene.step(self.rest, render=False)
        self.warm(self.capture["reset_render_frames"])
        return commanded

    def smoke(self, job, path):
        commanded = self.reset(job, symmetric_reference=job["symmetric_reference"])
        raw, _ = self.observe()
        png(path / "prepickup-nest-crop.png", nest_crop(raw["workspace"], job["carry_goal_pose"]))
        png(path / "empty-workspace.png", raw["workspace"])
        write(path / "capture.json", dict(commanded_positions_m=commanded, tick=self.scene.step_index))

    def place_trial(self, job, session, paths):
        self.reset(job)
        public, audit_dir, terminal = (paths[key] for key in ("public", "audit", "terminal"))
        raw, q0 = self.observe()
        scene = self.scene
        goal = job["carry_goal_pose"]
        trajectory = {scene.step_index: q0}
        record = dict(trial_id=job["trial_id"], carry_goal_pose=goal, arrived_encoder=False,
                      matched_hold_group=job["group"])
        audit = dict(job, session_id=session, start_tick=scene.step_index,
                     startup_physics_ticks=self.capture["startup_physics_ticks"])
        png(public / "prepickup-nest-crop.png", nest_crop(raw["workspace"], goal))

        def step(command):
            scene.step(torch.as_tensor(command, dtype=torch.float32, device=self.device).reshape(1, 9),
                       render=False)
            trajectory[scene.step_index] = scene.robot.data.joint_pos[0].detach().cpu().numpy().copy()

        def sense():
            return None, None, trajectory[scene.step_index]

        try:
            loc = localize_rack_scene(raw["workspace"], raw["wrist"], q0)
            tab, axis = loc["tab_xyz"], loc["tab_axis"]
            dest_xy, dest_axis = loc["nest_xy"], loc["rack_axis"]
            audit["observed_pickup_axis"] = [float(value) for value in axis]
            grasp = execute_grasp(sense, step, tab, axis, job["grasp_offset_mm"])
        except ValueError as error:
            audit["localization_error"] = str(error)
            grasp = {"lifted": False}
        lift_rgb, q_lift = self.observe()
        audit.update(lift_tick=scene.step_index, lifted_encoder=bool(grasp["lifted"]))
        if grasp["lifted"]:
            try:
                correction = held_offset((lift_rgb["workspace"], lift_rgb["wrist"], q_lift))
            except ValueError as error:
                audit["hold_reader_error"] = str(error)
            else:
                audit["lift_rgb_hold_center_mm"] = float(correction)
                carry = execute_carry(sense, step, dest_xy, dest_axis, correction)
                record["arrived_encoder"] = bool(carry["arrived"])

        raw, q_arrival = self.observe()
        at = scene.step_index
        if at - 3 not in trajectory:
            for _ in range(4):
                step(self.rest[0])
            raw, q_arrival = self.observe()
            at = scene.step_index
        ticks = list(range(at - 3, at + 1))
        hist = np.asarray([trajectory[tick] for tick in ticks], dtype=np.float32)
        if not np.array_equal(q_arrival, hist[-1]):
            raise RuntimeError("Arrival RGB and latest encoder tick disagree")
        audit.update(arrival_capture_tick=at, arrival_hist_ticks=ticks, place_start_tick=at,
                     place_executed=record["arrived_encoder"])
        for name in ("workspace", "wrist"):
            png(public / f"arrival-{name}.png", raw[name])
        np.savez_compressed(public / "encoders.npz", q_arrival_hist=hist,
                            tip_arrival=tip_pose(q_arrival)[0].astype(np.float32))

        settle_cmd = q_arrival
        if record["arrived_encoder"]:
            try:
                audit["arrival_rgb_hold_center_mm"] = float(held_offset((raw["workspace"], raw["wrist"], q_arrival)))
            except ValueError as error:
                audit["arrival_hold_reader_error"] = str(error)
            placed = execute_place(sense, step, dest_xy, dest_axis, correction)
            end = placed["end_obs"][2]
            audit.update(executor_release=bool(placed["released"]), withdrawal_end_tick=scene.step_index,
                         withdrawal_tip_z_m=float(tip_pose(end)[0][2]),
                         descent_min_tip_z_m=float(placed["min_tip_z_m"]), executor_stalled=bool(placed["stalled"]))
            jaw = JAW_OPEN_M if placed["released"] else JAW_CLOSED_M
            settle_cmd = np.r_[end[:7], jaw, jaw]
        audit["settle_start_tick"] = scene.step_index
        for _ in range(self.config["withdrawal_settle_ticks"]):
            step(settle_cmd)
        settled, _ = self.observe()
        png(terminal / "settled-workspace.png", settled["workspace"])
        png(terminal / "settled-outcome.png", settled["comparison"])
        audit["settled_tick"] = scene.step_index
        write(audit_dir / "audit_meta.json", audit)
        write(public / "record.json", record)
        return record


def run(folder, session):
    manifest, sessions = load_stage(folder, sources=True)
    jobs = next(row["jobs"] for row in sessions if row["session_id"] == session)
    smoke = manifest["dataset"] == "smoke"
    if manifest["dataset"] == "qualification":
        if not read(folder / "smoke/verification.json")["passed"]:
            raise ValueError("Qualifying placements require a passed smoke check")
        verify(folder / "smoke", read(folder / "smoke/verification.json")["files_sha256"])
    if manifest["dataset"] in ("confirmation", "train", "development", "locked"):
        out = folder.parents[1] if manifest["dataset"] in ("train", "development", "locked") else folder.parent
        qualification = read(out / "results/qualification.json")
        if not qualification["passed"] or qualification["selection"] != manifest["selection"]:
            raise ValueError("Collection requires the published qualification pair")
        if manifest["dataset"] != "confirmation":
            confirmation = read(out / "results/confirmation.json")
            if not confirmation["passed"] or confirmation["selection"] != manifest["selection"]:
                raise ValueError("Practice requires the published confirmation gate")
            if not (out / "results/confirmation-baseline.json").is_file():
                raise ValueError("Practice requires the frozen baseline receipt")
    # Paths are also protected if a caller launches this entry point directly.
    session_lock = (folder / "logs" / f"{session}.lock").open("a")
    fcntl.flock(session_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    slot_root = folder
    while slot_root.name != "guide-reversal-v1":
        if slot_root == slot_root.parent:
            raise ValueError("Collection must run under guide-reversal-v1")
        slot_root = slot_root.parent
    slots = []
    for index in (0, 1):
        slot = (slot_root / f".isaac-slot-{index}.lock").open("a")
        try:
            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            slot.close()
        else:
            slots.append(slot)
            break
    if not slots:
        raise RuntimeError("Both Isaac slots for this experiment are occupied")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    runner = None
    app = None
    for job in jobs:
        started = begin_attempt(folder, session, job, smoke)
        if started is None:
            continue
        attempt, paths = started
        if runner is None:
            app = check_start()
            runner = RackRunner(manifest)
        if smoke:
            runner.smoke(job, paths["capture"])
            record = {"trial_id": job["trial_id"], "capture_only": True}
        else:
            record = runner.place_trial(job, session, paths)
        finish_attempt(folder, session, job, attempt, paths)
        print({"session_id": session, **record}, flush=True)
    # Preserve the production collector's process shutdown, including flushed output.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("session_id")
    args = parser.parse_args()
    try:
        run(args.folder, args.session_id)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
