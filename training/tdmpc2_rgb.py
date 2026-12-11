"""Prepare two-view Task 1 RGB and test it with the upstream TD-MPC2 update."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import cv2
import numpy as np
import torch

UPSTREAM_COMMIT = "332f19e4aba4bffe2dc736f45ea7f7bdc585903a"
SIZE = 64
HISTORY = 3


def camera_pixels(rgb):
    small = cv2.resize(rgb, (SIZE, 48), interpolation=cv2.INTER_AREA)
    return np.pad(small.transpose(2, 0, 1), ((0, 0), (8, 8), (0, 0)))


def convert_episode(source, dest, entry):
    episode = source / entry["path"]
    meta = json.loads((episode / "episode.json").read_text())
    width, height = meta["per_view_wh"]
    if (width, height) != (640, 480) or meta["rgb_layout"] != ["workspace", "wrist"]:
        raise ValueError(f"Unexpected camera layout in {episode}")
    count = meta["frames"]
    dest.mkdir()
    pixels = np.lib.format.open_memmap(dest / "rgb.npy", mode="w+", dtype="uint8",
                                       shape=(count, 6, SIZE, SIZE))
    video = cv2.VideoCapture(str(episode / "rgb.mkv"), cv2.CAP_FFMPEG)
    try:
        for t in range(count):
            ok, frame = video.read()
            if not ok or frame.shape != (height, 2 * width, 3):
                raise ValueError(f"Invalid frame {t} in {episode}")
            for view in range(2):
                crop = frame[:, view*width:(view+1)*width]
                pixels[t, 3*view:3*view+3] = camera_pixels(crop[..., ::-1])
        if video.read()[0]:
            raise ValueError(f"Unexpected extra frames in {episode}")
    finally:
        video.release()
    pixels.flush()
    rows = [json.loads(line) for line in (episode / "trajectory.jsonl").read_text().splitlines()]
    if len(rows) != count or any(row["frame"] != i for i, row in enumerate(rows)):
        raise ValueError(f"Frame and command index mismatch in {episode}")
    action = np.asarray([row["joint_target_applied"] for row in rows], dtype=np.float32)
    if action.shape != (count, 9) or not np.isfinite(action).all():
        raise ValueError(f"Invalid joint command in {episode}")
    reward = np.zeros(count, dtype=np.float32)
    terminated = np.zeros(count, dtype=np.float32)
    reward[-1] = float(meta["result"]["success"])
    # A controller time limit truncates the episode, keeping the last state bootstrap-able.
    reason = meta["result"]["stop_reason"] or ""
    terminated[-1] = float(not reason.startswith("timeout:"))
    np.savez(dest / "labels.npz", action=action, reward=reward, terminated=terminated)
    return action[1:].min(axis=0), action[1:].max(axis=0)


def prepare(source, dest):
    entries = json.loads((source / "index.json").read_text())
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    bounds = []
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".tdmpc2-rgb-") as tmp:
        out = Path(tmp)
        for entry in entries:
            low, high = convert_episode(source, out / entry["episode_id"], entry)
            if entry["split"] == "train":
                bounds.append((low, high))
        lower = np.min([b[0] for b in bounds], axis=0)
        upper = np.max([b[1] for b in bounds], axis=0)
        if np.any(upper <= lower):
            raise ValueError("Cannot scale a constant action channel")
        manifest = {
            "source": os.path.relpath(source.resolve(), dest.resolve()), "upstream_commit": UPSTREAM_COMMIT,
            "observation": "uint8, history oldest to newest, each tick workspace RGB then wrist RGB, 64x48 with 8 black rows above and below",
            "history": HISTORY, "train_action_min": lower.tolist(), "train_action_max": upper.tolist(),
            "reward": "1 only on the final frame of a strictly successful task, otherwise 0",
            "terminated": "final frame only, except controller timeout is truncation; windows always stop at episode boundaries",
            "episodes": [{k:e[k] for k in ("episode_id", "split", "layout_id", "frames")} for e in entries],
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        out.rename(dest)


class PixelReplay:
    """Sample contiguous time-major windows in the format consumed by upstream TDMPC2.update."""
    def __init__(self, cache, split, batch_size, horizon, seed=1, device="cuda"):
        self.meta = json.loads((cache / "manifest.json").read_text())
        self.rng = np.random.default_rng(seed)
        self.batch_size, self.horizon, self.device = batch_size, horizon, device
        self.lower = np.asarray(self.meta["train_action_min"], dtype=np.float32)
        self.span = np.asarray(self.meta["train_action_max"], dtype=np.float32) - self.lower
        self.entries = []
        counts = []
        for episode in self.meta["episodes"]:
            if episode["split"] != split or episode["frames"] <= horizon:
                continue
            path = cache / episode["episode_id"]
            with np.load(path / "labels.npz") as f:
                labels = {k:f[k] for k in f.files}
            self.entries.append((np.load(path / "rgb.npy", mmap_mode="r"), labels))
            counts.append(episode["frames"] - horizon)
        if not counts:
            raise ValueError(f"No usable windows in {split}")
        self.ends = np.cumsum(counts)

    def sample(self):
        obs, actions, rewards, dones = [], [], [], []
        for draw in self.rng.integers(self.ends[-1], size=self.batch_size):
            idx = int(self.ends.searchsorted(draw, side="right"))
            first = int(draw - (self.ends[idx-1] if idx else 0))
            pixels, labels = self.entries[idx]
            times = np.arange(first, first+self.horizon+1)
            history = np.maximum(0, times[:, None] + np.arange(1-HISTORY, 1))
            obs.append(pixels[history].reshape(len(times), HISTORY*6, SIZE, SIZE))
            following = times[1:]
            actions.append(2*(labels["action"][following] - self.lower)/self.span - 1)
            rewards.append(labels["reward"][following, None])
            dones.append(labels["terminated"][following, None])
        def batch(values):
            return torch.from_numpy(np.stack(values, axis=1)).to(self.device)
        return batch(obs), batch(actions), batch(rewards), batch(dones), None


class DevicePixelReplay(PixelReplay):
    """Keep individual frames on-device and gather histories only for sampled windows."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        sizes = [len(data) for data, _ in self.entries]
        starts = np.cumsum([0] + sizes[:-1])
        total = sum(sizes)
        self.frame_start = torch.tensor(starts, device=self.device)
        self.window_start = torch.tensor(np.r_[0, self.ends[:-1]], device=self.device)
        self.offsets = torch.arange(self.horizon+1, device=self.device)[:, None]
        self.past = torch.arange(1-HISTORY, 1, device=self.device)
        self.frames = torch.empty((total, 6, SIZE, SIZE), dtype=torch.uint8, device=self.device)
        self.commands = torch.empty((total, 9), device=self.device)
        self.rewards = torch.empty(total, device=self.device)
        self.terminals = torch.empty(total, device=self.device)
        for start, (pixels, labels) in zip(starts, self.entries):
            region = slice(start, start + len(pixels))
            self.frames[region].copy_(torch.from_numpy(pixels.copy()))
            self.commands[region].copy_(torch.from_numpy(2*(labels["action"]-self.lower)/self.span-1))
            self.rewards[region].copy_(torch.from_numpy(labels["reward"]))
            self.terminals[region].copy_(torch.from_numpy(labels["terminated"]))

    def sample(self):
        draws = self.rng.integers(self.ends[-1], size=self.batch_size)
        episodes = torch.as_tensor(self.ends.searchsorted(draws, side="right"), device=self.device)
        starts = self.frame_start[episodes]
        times = self.offsets + starts + torch.as_tensor(draws, device=self.device) - self.window_start[episodes]
        history = torch.maximum(starts[None, :, None], times[:, :, None] + self.past)
        obs = self.frames[history].flatten(2, 3)
        following = times[1:]
        return obs, self.commands[following], self.rewards[following, None], self.terminals[following, None], None


def make_agent(upstream, meta, batch_size, horizon, action_dim=9):
    from omegaconf import OmegaConf
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError(f"Expected TD-MPC2 {UPSTREAM_COMMIT}, found {revision}")
    sys.path.insert(0, str(upstream.resolve() / "tdmpc2"))
    from tdmpc2 import TDMPC2
    train_lengths = [e["frames"]-1 for e in meta["episodes"] if e["split"]=="train"]
    cfg = OmegaConf.load(upstream / "tdmpc2/config.yaml")
    cfg.merge_with(dict(obs="rgb", obs_shape={"rgb":[18, SIZE, SIZE]}, action_dim=action_dim, task_dim=0,
                        episode_length=round(float(np.median(train_lengths))), episodic=True, multitask=False,
                        compile=False, horizon=horizon, batch_size=batch_size,
                        bin_size=(cfg.vmax-cfg.vmin)/(cfg.num_bins-1)))
    return TDMPC2(cfg)


def check_training(cache, upstream, batch_size=8, timed_steps=0, device_replay=False):
    torch.manual_seed(1)
    replay_type = DevicePixelReplay if device_replay else PixelReplay
    replay = replay_type(cache, "train", batch_size=batch_size, horizon=3)
    agent = make_agent(upstream, replay.meta, batch_size, replay.horizon)
    weight = agent.model._encoder["rgb"][2].weight
    initial = weight.detach().clone()
    updates = []
    warmup = 4 if timed_steps else 0
    elapsed_start = None
    for step in range(warmup + (timed_steps or 2)):
        if step == warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            elapsed_start = perf_counter()
        metrics = agent.update(replay)
        numbers = {k:float(v) for k,v in metrics.items()}
        if not all(np.isfinite(v) for v in numbers.values()):
            raise RuntimeError(numbers)
        updates.append(numbers)
    torch.cuda.synchronize()
    elapsed = perf_counter() - elapsed_start
    delta = (weight.detach() - initial).abs().max().item()
    if delta <= 0:
        raise RuntimeError("No change in RGB encoder weights")
    report = dict(upstream_commit=UPSTREAM_COMMIT, device=torch.cuda.get_device_name(),
                  training_episodes=len(replay.entries), observation_shape=[4,batch_size,18,64,64],
                  replay="GPU" if device_replay else "memory-mapped files",
                  max_encoder_weight_change=delta, updates=updates if not timed_steps else updates[-1:],
                  model_parameters=sum(p.numel() for p in agent.model.parameters() if p.device.type != "meta"),
                  warmup_steps=warmup, measured_steps=timed_steps or 2, elapsed_s=elapsed,
                  updates_per_second=(timed_steps or 2)/elapsed,
                  peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                  peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    suffix = "_gpu_replay" if device_replay else ""
    filename = f"benchmark_batch{batch_size}{suffix}.json" if timed_steps else f"smoke{suffix}.json"
    (cache / filename).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    p = modes.add_parser("prepare")
    p.add_argument("source", type=Path)
    p.add_argument("cache", type=Path)
    p = modes.add_parser("smoke")
    p.add_argument("cache", type=Path)
    p.add_argument("upstream", type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--timed-steps", type=int, default=0)
    p.add_argument("--device-replay", action="store_true")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.source, args.cache)
    else:
        if args.batch_size <= 0 or args.timed_steps < 0:
            parser.error("batch size must be positive and timed steps nonnegative")
        check_training(args.cache, args.upstream, args.batch_size, args.timed_steps, args.device_replay)
