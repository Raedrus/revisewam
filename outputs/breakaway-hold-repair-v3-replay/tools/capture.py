"""Record real simulator frames while replaying the sealed commands in fresh output storage."""
import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import traceback

import cv2
import numpy as np
import torch

from training.breakaway_hold_repair_v3.common import ROOT, OUT, read, verify, write, digest
from training.breakaway_hold_repair_v3.pickup_policy import DEST, read_frozen
from training.guide_reversal.collector import check_start
from training.guide_reversal.prepickup_scene import PrepickupRunner

HERE = Path(__file__).resolve().parent.parent
FPS = 15
STRIDE = 2
CAMERAS = ("workspace", "wrist", "comparison")
WIDTH, HEIGHT = 640, 480


@contextmanager
def slot():
    for i in range(2):
        with (HERE / f".isaac-{i}.lock").open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            yield
            return
    raise RuntimeError("Both replay worker slots are occupied")


class VideoRunner(PrepickupRunner):
    stream = None

    def reset(self, job):
        self.stage = -1
        self.initial_tick = None
        super().reset(job)

    def frame(self, rgb, q):
        for camera in CAMERAS:
            frame = cv2.resize(rgb[camera], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            self.stream.write(frame.tobytes())
        self.frames.append(dict(tick=self.scene.step_index - self.initial_tick, joints=q.tolist()))

    def observe(self):
        rgb, q = super().observe()
        if self.stream is not None:
            self.stage += 1
            if self.initial_tick is None:
                self.initial_tick = self.scene.step_index
                self.frame(rgb, q)
            self.events.append(dict(event=("start", "lift_end", "arrival", "settled")[self.stage],
                                    tick=self.scene.step_index - self.initial_tick,
                                    frame=(self.scene.step_index - self.initial_tick) / STRIDE))
        return rgb, q

    def record(self, job, offset, folder, common):
        for subfolder in ("public", "audit", "terminal"):
            (folder / subfolder).mkdir(parents=True)
        for camera in CAMERAS:
            if not camera:
                raise ValueError("Camera name is empty")
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        # Feed each three-view sample as three consecutive frames, then tile the synchronized views.
        command += ["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{WIDTH}x{HEIGHT}",
                    "-framerate", str(FPS * len(CAMERAS)), "-i", "-", "-vf", "tile=3x1",
                    "-an", "-c:v", "libx264", "-threads", "2", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(folder / "cameras.mp4")]
        original_step = self.scene.step
        self.events, self.frames = [], []

        def step(target, *, render=True):
            original_step(target, render=render)
            if self.initial_tick is not None and (self.scene.step_index - self.initial_tick) % STRIDE == 0:
                rgb, q = super(VideoRunner, self).observe()
                self.frame(rgb, q)

        with subprocess.Popen(command, stdin=subprocess.PIPE) as ffmpeg:
            self.stream = ffmpeg.stdin
            self.scene.step = step
            try:
                self.execute(job, offset, *(folder / sub for sub in ("public", "audit", "terminal")), common)
            finally:
                self.scene.step = original_step
                self.stream = None
                ffmpeg.stdin.close()
            if ffmpeg.wait() != 0:
                raise RuntimeError("FFmpeg failed to encode the three-camera recording")
        if len(self.events) != 4 or len(self.frames) != self.events[-1]["tick"] // STRIDE + 1:
            raise ValueError("Unexpected recording cadence or stage count")
        write(folder / "timeline.json", dict(fps=FPS, control_hz=30, sampling_stride=STRIDE,
                                             events=self.events, frames=self.frames))


def run(setting):
    manifest = read_frozen()
    decision_seal = DEST / "decisions.sha256.json"
    verify(DEST, read(decision_seal))
    verification = read(OUT / "results/verification.json")
    verify(OUT, verification["results"])
    report = read(OUT / "results/prepickup.json")
    job, = [j for j in manifest["scenes"]
            if j["reset"] == 0 and j["setting"] == setting and j["pickup_condition"] == "close"]
    scene = report["scenes"][job["scene_id"]]
    common = DEST / "starts" / job["scene_id"]
    verify(common, read(common / "receipt.json"))
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with slot():
        app = check_start()
        runner = VideoRunner(manifest, job)
        for offset in job["order"]:
            stem = f"{setting.lower()}-{offset:+d}"
            folder = HERE / "media" / stem
            trial = job["branches"][str(offset)]
            original_receipt = DEST / "audit/attempts" / trial / "receipt.json"
            verify(DEST, read(original_receipt)["files_sha256"])
            runner.record(job, offset, folder, common)
            old_meta = read(DEST / "audit/trials" / trial / "outcomes.json")
            new_meta = read(folder / "audit/outcomes.json")
            same_sensors = {}
            for rel, filename in (("public", "arrival-workspace.png"), ("public", "arrival-wrist.png"),
                                  ("public", "lift-wrist.png"), ("terminal", "settled-workspace.png"),
                                  ("terminal", "settled-outcome.png")):
                old = DEST / ("trials" if rel == "public" else "scoring") / trial / filename
                same_sensors[filename] = digest(old) == digest(folder / rel / filename)
            with np.load(DEST / "trials" / trial / "encoders.npz", allow_pickle=False) as a:
                with np.load(folder / "public/encoders.npz", allow_pickle=False) as b:
                    encoder_delta = float(np.max(np.abs(a["q_arrival_hist"] - b["q_arrival_hist"])))
            write(folder / "provenance.json", {
                "kind": "new rendered replay of an archived trial", "scope": "simulated known Fixture A",
                "scene_id": scene["scene_id"], "command_mm": offset, "archived_branch": trial,
                "archived_label": scene["outcomes"][str(offset)]["label"],
                "decision_seal_sha256": digest(decision_seal),
                "archived_attempt_receipt_sha256": digest(original_receipt),
                "archived_lifted": old_meta["lifted"], "archived_arrived": old_meta["arrived"],
                "replay_lifted": new_meta["lifted"], "replay_arrived": new_meta["arrived"],
                "arrival_encoder_max_delta": encoder_delta, "rgb_sha256_matches": same_sensors,
            })
            print(setting, offset, "rendered", len(runner.frames), "frames", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("setting", choices=("OI", "IO"))
    args = cli.parse_args()
    try:
        run(args.setting)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
