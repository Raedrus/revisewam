"""Execute the archived commands and score their new terminal simulator state."""
from argparse import ArgumentParser
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import os
import sys
import traceback

import cv2
import numpy as np
import torch

from training.breakaway_hold_repair_v3.common import OUT as V3, ROOT, digest, read, verify, write
from training.breakaway_hold_repair_v3.pickup_policy import DEST, read_frozen
from training.guide_reversal.collector import check_start
from training.guide_reversal.prepickup_scene import PrepickupRunner
from training.rack_skills import finger_gap_m, tip_pose

from .terminal import SeatGeometry, score_terminal

OUT = ROOT / "outputs/fixture-a-terminal-gt-audit"


@contextmanager
def slot():
    for i in range(2):
        with (OUT / f".isaac-{i}.lock").open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield
            return
    raise RuntimeError("Both Isaac workers are occupied")


def read_seat(stage):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=False)

    def extents(path):
        prim = stage.GetPrimAtPath(path)
        if not prim.IsValid():
            raise ValueError(f"Missing fixture prim {path}")
        interval = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = np.asarray(interval.GetMin()), np.asarray(interval.GetMax())
        if not np.isfinite(np.r_[lo, hi]).all() or not np.all(hi > lo):
            raise ValueError(f"Invalid collision envelope for {path}")
        return lo, hi

    low, high = extents("/World/Fixture/Seat")
    far_high = extents("/World/Fixture/EndStopFar")[1]
    near_low = extents("/World/Fixture/EndStopNear")[0]
    left_high = [extents(f"/World/AdjustableAVisual/Guide{end}L/Box")[1][1] for end in ("Far", "Near")]
    right_low = [extents(f"/World/AdjustableAVisual/Guide{end}R/Box")[0][1] for end in ("Far", "Near")]
    seat = SeatGeometry(float(high[2]), (float(max(low[0], far_high[0])), float(max(low[1], *left_high))),
                        (float(min(high[0], near_low[0])), float(min(high[1], *right_low))))
    if not np.isclose(seat.floor_z_m, .009, atol=.00001) or not np.allclose(
        np.asarray(seat.upper_xy_m) - seat.lower_xy_m, (.094, .028), atol=.00002
    ):
        raise ValueError(f"Unexpected dimensions for Fixture A: {seat}")
    return seat


class SampledReplay(PrepickupRunner):
    """Match the previous continuous replay's every-other-tick sensor capture."""

    def reset(self, job):
        self.start_tick = None
        return super().reset(job)

    def observe(self):
        rgb, q = super().observe()
        if self.start_tick is None:
            self.start_tick = self.scene.step_index
        return rgb, q

    def execute(self, *args):
        advance = self.scene.step

        def step(cmd, *, render=True):
            advance(cmd, render=render)
            if self.start_tick is not None and (self.scene.step_index - self.start_tick) % 2 == 0:
                self.observe()

        self.scene.step = step
        try:
            return super().execute(*args)
        finally:
            self.scene.step = advance


def run(setting, mode):
    manifest = read_frozen()
    decision_seal = DEST / "decisions.sha256.json"
    verify(DEST, read(decision_seal))
    verify(V3, read(V3 / "results/verification.json")["results"])
    decisions = read(DEST / "decisions.json")
    job, = [j for j in manifest["scenes"]
            if j["reset"] == 0 and j["setting"] == setting and j["pickup_condition"] == "close"]
    sid = job["scene_id"]
    start = DEST / "starts" / sid
    verify(start, read(start / "receipt.json"))
    expected = 12 if setting == "OI" else 32
    selected = decisions[sid]["seeds"]["0"]["choices"]["weighted"]["rvq-v3"]
    if int(selected) != expected:
        raise ValueError("Archived choice differs from the fixed audit case")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    root = OUT / f"{setting.lower()}-{mode}"
    root.mkdir()
    with slot():
        app = check_start()
        recording = mode.startswith("video-")
        if recording:
            source = ROOT / "outputs/breakaway-hold-repair-v3-replay/tools/capture.py"
            loader = spec_from_file_location("archived_replay_capture", source)
            capture = module_from_spec(loader)
            loader.loader.exec_module(capture)
            runner_type = capture.VideoRunner
        else:
            runner_type = SampledReplay if mode == "sampled" else PrepickupRunner
        runner = runner_type(manifest, job)
        for cmd in job["order"]:
            archived_trial = job["branches"][str(cmd)]
            verify(DEST, read(DEST / "audit/attempts" / archived_trial / "receipt.json")["files_sha256"])
            branch = root / f"{cmd:+d}"
            channels = [branch / part for part in ("public", "audit", "terminal")]
            # The existing controller completes before any evaluator GT is accessed.
            if recording:
                runner.record(job, cmd, branch, start)
            else:
                for p in channels:
                    p.mkdir(parents=True)
                runner.execute(job, cmd, *channels, start)
            seat = read_seat(runner.scene.sim.get_initial_stage())
            state = runner.scene.payload.data.root_link_state_w[0].detach().cpu().numpy()
            joints = runner.scene.robot.data.joint_pos[0].detach().cpu().numpy()
            verdict = score_terminal(state, seat, tip_z_m=float(tip_pose(joints)[0][2]),
                                     finger_gap_m=finger_gap_m(joints))
            write(branch / "ground-truth.json", dict(setting=setting, mode=mode, scene_id=sid,
                 command_mm=cmd, selected=int(selected), archive=archived_trial, terminal_tick=runner.scene.step_index,
                 decision_seal_sha256=digest(decision_seal), seat_geometry=asdict(seat), **verdict))
            print(setting, mode, cmd, verdict["status"], round(verdict["max_bottom_clearance_mm"], 4), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=("OI", "IO"))
    parser.add_argument("mode", choices=("sparse", "sampled", "video-1", "video-2"))
    args = parser.parse_args()
    try:
        run(args.setting, args.mode)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
