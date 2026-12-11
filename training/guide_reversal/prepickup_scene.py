"""Capture or execute one matched pre-pickup scene after the locked A pass."""
import argparse
import fcntl
import itertools
import math
import os
import sys
import traceback

import cv2
import numpy as np
import torch

from .adapter import GuideReversalA, write_pose
from .collector import HEIGHT, WIDTH, RackRunner, check_start, held_offset, nest_crop, png
from .protocol import GOAL, OUT, digest, read, seal, verify, write

from breakaway import execute_breakaway
from training.rack_skills import JAW_CLOSED_M, JAW_OPEN_M, execute_carry, execute_place, localize_rack_scene, tip_pose

ROOT = OUT / "prepickup"


class PrepickupRunner(RackRunner):
    def __init__(self, manifest, job):
        from isaaclab.assets import RigidObject, RigidObjectCfg
        import isaaclab.sim as sim_utils
        from omni.physx import get_physx_interface
        from pxr import UsdGeom
        from sim.cameras import aim_workspace
        from sim.rack_scene import PREVIEW_ARM, RackScene, TAB_SIZE, TAB_START
        from sim.scene import PandaTabletopScene, material
        from sim.wrist_mount import DEFAULT_WRIST

        self.capture = manifest["capture"]
        self.config = manifest["breakaway"]
        capture, config = self.capture, self.config
        dx, dy, angle = job["reset_jitter"]
        self.yaw = math.radians(angle)
        self.tab_start = np.asarray(TAB_START) + np.array([dx, dy, 0.]) / 1000
        tab_start, yaw = self.tab_start, self.yaw
        park = (.78, .29, .12)
        self.park = park

        class Scene(RackScene):
            def __init__(self):
                self.fixture, self.side, self.lip, self.tab_yaw = "A", "right", "near", 0.
                PandaTabletopScene.__init__(self, WIDTH, HEIGHT, wrist_profile=DEFAULT_WRIST,
                                            workspace_profile=capture["workspace_profile"],
                                            arm_start=PREVIEW_ARM, compare_workspace_profile="front_oblique")
                aim_workspace(self.cameras["comparison"], capture["outcome_eye_m"]["right"],
                              capture["outcome_aim_m"]["right"])

            def _spawn_fixture(self):
                super()._spawn_fixture()
                self.adjustable = GuideReversalA(self, RigidObject, RigidObjectCfg, sim_utils,
                                                 self.sim.get_initial_stage(), UsdGeom)
                gap = job["stop_gap_mm"]
                if gap is not None:
                    size = np.array(config["stop_dimensions_mm"]) / 1000
                    xy = tab_start[:2] - np.array([math.cos(yaw), math.sin(yaw)]) * (
                        TAB_SIZE[0] / 2 + gap / 1000 + size[0] / 2
                    )
                    block = sim_utils.CuboidCfg(
                        size=tuple(size), visual_material=material((.14, .57, .16)),
                        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001, rest_offset=0.),
                    )
                    block.func("/World/PickupStop", block, translation=(*xy, size[2] / 2),
                               orientation=(math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)))

        self.scene = Scene()
        self.rest = self.scene.robot.data.default_joint_pos.clone()
        self.device = self.scene.robot.device
        self.publish = get_physx_interface().update_transformations
        write_pose(self.scene.payload, park)
        for _ in range(capture["startup_physics_ticks"]):
            self.scene.step(self.rest, render=False)
        self.warm(capture["startup_render_frames"])

    def reset(self, job):
        scene = self.scene
        scene.reset()
        write_pose(scene.payload, self.park)
        scene.adjustable.move(job["lip_x_mm"], *job["guide_magnitudes_mm"])
        for _ in range(self.config["kinematic_settle_ticks"]):
            scene.step(self.rest, render=False)
        write_pose(scene.payload, self.tab_start, self.yaw)
        for _ in range(self.config["settle_ticks"]):
            scene.step(self.rest, render=False)
        self.warm(self.capture["reset_render_frames"])

    def start(self, job, path):
        self.reset(job)
        rgb, q = self.observe()
        path.mkdir(parents=True)
        for view in ("workspace", "wrist"):
            png(path / f"start-{view}.png", rgb[view])
        png(path / "prepickup-nest-crop.png", nest_crop(rgb["workspace"], GOAL))
        np.savez(path / "encoders.npz", q_start=q, tip_start=tip_pose(q)[0].astype(np.float32))

    def execute(self, job, offset, public, audit, scoring, common):
        self.reset(job)
        rgb, q0 = self.observe()
        history = [q0]
        with np.load(common / "encoders.npz", allow_pickle=False) as initial:
            start = {key: initial[key] for key in ("q_start", "tip_start")}
        meta = dict(lifted=False, arrived=False,
                    max_start_joint_delta=float(np.max(abs(q0 - start["q_start"]))))
        for view in ("workspace", "wrist"):
            png(audit / f"replay-start-{view}.png", rgb[view])
        png(audit / "replay-nest-crop.png", nest_crop(rgb["workspace"], GOAL))

        def step(cmd):
            self.scene.step(torch.as_tensor(cmd, dtype=torch.float32, device=self.device).reshape(1, 9),
                            render=False)
            history.append(self.scene.robot.data.joint_pos[0].detach().cpu().numpy().copy())

        def sense():
            return None, None, history[-1]

        try:
            loc = localize_rack_scene(rgb["workspace"], rgb["wrist"], q0)
            references = [cv2.cvtColor(cv2.imread(str(common / f"start-{view}.png")), cv2.COLOR_BGR2RGB)
                          for view in ("workspace", "wrist")]
            reference = localize_rack_scene(*references, start["q_start"])
            meta["start_tab_rgb_delta_mm"] = float(1000 * np.linalg.norm(loc["tab_xyz"] - reference["tab_xyz"]))
            result = execute_breakaway(sense, step, loc["tab_xyz"], loc["tab_axis"], offset,
                                       self.config["stroke_mm"], self.config["light_jaw_target_mm"])
            meta["lifted"] = bool(result["lifted"])
        except ValueError as error:
            meta["pickup_error"] = str(error)
        lift, q_lift = self.observe()
        png(public / "lift-wrist.png", lift["wrist"])
        if meta["lifted"]:
            try:
                hold = held_offset((lift["workspace"], lift["wrist"], q_lift))
                move = execute_carry(sense, step, loc["nest_xy"], loc["rack_axis"], hold)
                meta["arrived"] = bool(move["arrived"])
            except ValueError as error:
                meta["carry_error"] = str(error)
        while len(history) < 4:
            step(self.rest[0])
        arrival, qa = self.observe()
        if not np.array_equal(qa, history[-1]):
            raise ValueError("Arrival RGB is not aligned to the final encoder tick")
        for view in ("workspace", "wrist"):
            png(public / f"arrival-{view}.png", arrival[view])
        np.savez_compressed(public / "encoders.npz", **start, q_lift=q_lift,
                            tip_lift=tip_pose(q_lift)[0].astype(np.float32),
                            q_arrival_hist=np.stack(history[-4:]), tip_arrival=tip_pose(qa)[0].astype(np.float32))
        settle = qa
        if meta["arrived"]:
            placed = execute_place(sense, step, loc["nest_xy"], loc["rack_axis"], hold)
            jaw = JAW_OPEN_M if placed["released"] else JAW_CLOSED_M
            settle = np.r_[placed["end_obs"][2][:7], jaw, jaw]
        meta["settle_ticks"] = self.config["withdrawal_settle_ticks"]
        for _ in range(meta["settle_ticks"]):
            step(settle)
        final, _ = self.observe()
        png(scoring / "settled-workspace.png", final["workspace"])
        png(scoring / "settled-outcome.png", final["comparison"])
        write(audit / "outcomes.json", meta)


def run(index, phase):
    from .prepickup import frozen_plan

    manifest = frozen_plan()
    job = manifest["scenes"][index]
    ident = job["scene_id"]
    local_lock = (ROOT / "logs" / f"{ident}.lock").open("a")
    fcntl.flock(local_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    slot = None
    for number in (0, 1):
        candidate = (OUT / f".isaac-slot-{number}.lock").open("a")
        try:
            fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            candidate.close()
        else:
            slot = candidate
            break
    if slot is None:
        raise RuntimeError("Both Isaac slots for this experiment are occupied")
    common = ROOT / "starts" / ident
    receipt = common / "receipt.json"
    if phase == "capture" and receipt.is_file():
        verify(common, read(receipt))
        return
    if phase == "execute":
        verify(ROOT, read(ROOT / "decisions.sha256.json"))
        verify(common, read(receipt))
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    app = check_start()
    runner = PrepickupRunner(manifest, job)
    if phase == "capture":
        if common.exists():
            number = sum(1 for _ in common.parent.glob(f"{ident}-partial-*")) + 1
            common.rename(common.with_name(f"{ident}-partial-{number}"))
        runner.start(job, common)
        write(receipt, seal(common, sorted(path.name for path in common.iterdir())))
        return
    for offset in job["order"]:
        trial = job["branches"][str(offset)]
        public, audit, scoring = (ROOT / channel / trial for channel in ("trials", "audit/trials", "scoring"))
        lineage = ROOT / "audit/attempts" / trial
        lineage.mkdir(parents=True, exist_ok=True)
        finished = lineage / "receipt.json"
        if finished.is_file():
            verify(ROOT, read(finished))
            continue
        attempts = sorted(path for path in lineage.iterdir() if path.is_dir())
        if attempts:
            for path in (public, audit, scoring):
                if path.exists():
                    path.rename(attempts[-1] / f"partial-{path.parent.name}" if path != audit
                                else attempts[-1] / "partial-audit")
        attempt = lineage / f"{len(attempts) + 1:03d}"
        attempt.mkdir()
        write(attempt / "start.json", dict(scene_id=ident, branch_id=trial,
                                          retries=attempts[-1].name if attempts else None,
                                          decision_seal_sha256=digest(ROOT / "decisions.sha256.json")))
        for folder in (public, audit, scoring):
            folder.mkdir(parents=True)
        runner.execute(job, offset, public, audit, scoring, common)
        write(public / "record.json", dict(trial_id=trial, scene_group=ident, grasp_offset_mm=offset,
                                          carry_goal_pose=GOAL))
        paths = sorted(str(path.relative_to(ROOT))
                       for path in itertools.chain(public.iterdir(), audit.iterdir(), scoring.iterdir()))
        write(finished, seal(ROOT, paths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int)
    parser.add_argument("phase", choices=("capture", "execute"))
    args = parser.parse_args()
    try:
        run(args.index, args.phase)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
