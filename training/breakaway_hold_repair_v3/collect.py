"""Acquire precommitted prepared-hold trials in fresh Isaac workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from math import atan2
from typing import Callable, Tuple
import os
import subprocess
import sys
import traceback

import cv2
import numpy as np
import torch

from training.guide_reversal.collector import (
    RackRunner, begin_attempt, check_start, finish_attempt, held_offset, nest_crop, png, write,
)
from training.rack_skills import (
    JAW_CLOSED_M, JAW_OPEN_M, _move_tip, execute_carry, execute_place, finger_gap_m,
    ik_step, localize_rack_scene, tip_pose,
)

from .common import OUT, PYTHON, ROOT, read, record_command, verify
from .protocol import STAGES, load_stage

ENV=dict(PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")


def execute_grasp_at_z(
    observe: Callable[[], Tuple[np.ndarray, np.ndarray, np.ndarray]],
    step: Callable[[np.ndarray], None],
    tab_xyz: np.ndarray,
    tab_axis: np.ndarray,
    grasp_mm: float,
    grasp_z_m: float = 0.013,
) -> dict:
    """Approach, descend, close on the tab at grasp_mm, and lift vertically."""
    axis = np.asarray(tab_axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    pick_xy = np.asarray(tab_xyz[:2], dtype=np.float64) + (grasp_mm / 1000.0) * axis
    yaw = float(atan2(axis[1], axis[0]))

    # 1. Pre-grasp hover above pickup point (converge XY, Z, and wrist yaw).
    _move_tip(
        observe, step, np.r_[pick_xy, 0.110], yaw, JAW_OPEN_M,
        ticks=110, max_dq=0.085, tol_xyz=0.0025, tol_yaw_rad=0.03,
    )
    # 2. Vertical descent to grip height.
    _move_tip(
        observe, step, np.r_[pick_xy, float(grasp_z_m)], yaw, JAW_OPEN_M,
        ticks=70, max_dq=0.060, tol_xyz=0.0015, tol_yaw_rad=0.03,
    )
    # 3. Smooth finger closure + hold.
    obs = observe()
    for t in range(18):
        jaw = JAW_OPEN_M + (JAW_CLOSED_M - JAW_OPEN_M) * ((t + 1) / 18.0)
        step(ik_step(obs[2], np.r_[pick_xy, float(grasp_z_m)], yaw, jaw, max_dq=0.030))
        obs = observe()
    _move_tip(observe, step, np.r_[pick_xy, float(grasp_z_m)], yaw, JAW_CLOSED_M, ticks=12, max_dq=0.030)
    # 4. Vertical lift to transit altitude.
    res = _move_tip(
        observe, step, np.r_[pick_xy, 0.145], yaw, JAW_CLOSED_M,
        ticks=75, max_dq=0.075, tol_xyz=0.003,
    )
    ws, wr, q = res["obs"]
    cur_tip, _, _ = tip_pose(q)
    gap = finger_gap_m(q)
    lifted = bool(0.018 <= gap <= 0.030 and cur_tip[2] >= 0.110)
    return dict(lifted=lifted, gap_m=gap, tip_xyz=cur_tip.tolist(), obs=(ws, wr, q))


class DepthRackRunner(RackRunner):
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
            grasp = execute_grasp_at_z(sense, step, tab, axis, job["grasp_offset_mm"], job["grasp_z_m"])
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



@contextmanager
def isaac_slot():
    for i in range(2):
        with (OUT/f".isaac-{i}.lock").open("a") as stream:
            try:
                fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield
            return
    raise RuntimeError("Both Isaac worker slots are occupied")


def one(stage,ident):
    folder,manifest,sessions=load_stage(stage)
    jobs=next(row["jobs"] for row in sessions if row["session_id"]==ident)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with isaac_slot(), (folder/"logs"/f"{ident}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        runner=None
        for job in jobs:
            started=begin_attempt(folder,ident,job,False)
            if started is None:
                continue
            attempt,paths=started
            if runner is None:
                app=check_start()
                runner=DepthRackRunner(manifest)
            row=runner.place_trial(job,ident,paths)
            finish_attempt(folder,ident,job,attempt,paths)
            print(row,flush=True)


def launch(stage):
    folder,_,sessions=load_stage(stage)
    seal_name = "smoke-precommit.json" if stage == "smoke" else "precommit.json"
    verify(ROOT, read(OUT / seal_name)["sources"])
    def worker(session):
        ident=session["session_id"]
        args=[PYTHON,"-u","-m","training.breakaway_hold_repair_v3.collect",stage,ident]
        record_command(OUT,["env",*[f"{k}={v}" for k,v in ENV.items()],*args])
        with (folder/"logs"/f"{ident}.log").open("a") as stream:
            subprocess.run(args,cwd=ROOT,env=os.environ|ENV,stdout=stream,stderr=subprocess.STDOUT,check=True)
    with ThreadPoolExecutor(max_workers=min(len(sessions),2)) as pool:
        list(pool.map(worker,sessions))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=STAGES)
    parser.add_argument("session",nargs="?")
    args=parser.parse_args()
    if args.session is None:
        launch(args.stage)
    else:
        try:
            one(args.stage,args.session)
        except BaseException:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
