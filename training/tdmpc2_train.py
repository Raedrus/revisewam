"""The active TD-MPC2 entry point for the recorded 30 Hz Panda dataset."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
REVISION = "332f19e4aba4bffe2dc736f45ea7f7bdc585903a"
UPSTREAM = ROOT / "outputs/upstream" / f"tdmpc2-{REVISION[:8]}"
DELTA_LIMIT = .055
FINGER_LIMIT = .04


class CameraJointEncoder(nn.Module):
    """Upstream RGB CNN with a learned fusion layer for the nine measured joints."""

    def __init__(self, image_encoder, latent_dim):
        super().__init__()
        self.image = image_encoder
        self.fusion = nn.Sequential(nn.Linear(latent_dim + 9, latent_dim), nn.LayerNorm(latent_dim),
                                    nn.Mish(), nn.Linear(latent_dim, latent_dim))

    def forward(self, observation):
        rgb = observation["rgb"]
        joints = observation["joints"]
        leading = rgb.shape[:-3]
        image = self.image(rgb.reshape(-1, 18, 64, 64))
        latent = self.fusion(torch.cat((image, joints.reshape(-1, 9)), dim=-1))
        return latent.unflatten(-1, (-1, 8)).softmax(-1).flatten(-2).reshape(*leading, -1)


def hold_reward(rows):
    """Convert recorded geometry and contact to the authorized scalar hold reward."""
    mask = np.array([r["contact_substeps"] for r in rows])
    assert mask.shape == (len(rows), 4)
    z = np.array([r["cube_pos_m"][2] for r in rows])
    in_hand = np.array([r["cube_pos_in_hand_m"] for r in rows])
    contact = ((mask & 4) != 0).all(axis=1)
    unsupported = ((mask & (1 | 8 | 16)) == 0).all(axis=1)
    qualifies = contact & unsupported & (z > z[0] + .005)
    qualifies &= np.linalg.norm(in_hand - [0, 0, .103], axis=1) <= .045
    reward = np.zeros(len(rows), np.float32)
    streak = 0
    for i, held in enumerate(qualifies):
        streak = streak + 1 if held else 0
        reward[i] = streak >= 90
    return reward


def episode(entry, dataset, pixels, *, native_pixels=False):
    folder = dataset / entry["path"]
    meta = json.loads((folder / "episode.json").read_text())
    assert meta["fps"] == 30 and meta["physics_hz"] == 120
    assert meta["action_alignment"] == "joint target applied for the control interval ending at this frame"
    assert meta["rgb_layout"] == ["workspace", "wrist"]
    rows = [json.loads(line) for line in (folder / "trajectory.jsonl").read_text().splitlines()]
    q = np.array([r["joint_pos"] for r in rows], np.float32)
    target = np.array([r["joint_target_applied"] for r in rows], np.float32)
    raw = np.load(pixels / entry["episode_id"] / "rgb.npy", mmap_mode="r")
    n = len(rows)
    assert raw.shape == (n, 6, 64, 64) and q.shape == target.shape == (n, 9)
    assert raw.dtype == np.uint8 and np.isfinite(q).all() and np.isfinite(target).all()
    assert all(r["frame"] == i and r["sim_step"] == rows[0]["sim_step"] + i for i, r in enumerate(rows))
    assert np.array_equal(q[0], target[0])
    history = np.maximum(0, np.arange(n)[:, None] + [-2, -1, 0])
    cameras = raw[:, :3] if native_pixels else raw
    rgb = cameras[history].reshape(n, -1, 64, 64)
    action = np.full_like(target, np.nan)
    action[1:, :7] = (target[1:, :7] - q[:-1, :7]) / DELTA_LIMIT
    action[1:, 7:] = 2 * target[1:, 7:] / FINGER_LIMIT - 1
    if abs(action[1:]).max() > 1.00004:
        raise ValueError(f"Out-of-range action in {folder}")
    np.clip(action, -1, 1, out=action)
    reward = hold_reward(rows)
    positives = int(reward[1:].sum())
    reward[0] = np.nan
    end = np.zeros(n, np.float32)
    end[0] = np.nan
    # A recording boundary truncates replay. The source success flag is not a training field.
    obs = torch.from_numpy(rgb)
    if not native_pixels:
        obs = TensorDict({"rgb": obs,
                          "joints": torch.from_numpy(q / np.array([3] * 7 + [.04] * 2, np.float32))}, [n])
    return TensorDict({"obs": obs, "action": torch.from_numpy(action),
                       "reward": torch.from_numpy(reward), "terminated": torch.from_numpy(end)}, [n]), positives


def upstream_agent(steps, batch, rows, typical_length, *, native_pixels=False, action_dim=9):
    if subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip() != REVISION:
        raise RuntimeError("Unexpected upstream TD-MPC2 revision")
    if subprocess.check_output(["git", "-C", str(UPSTREAM), "status", "--porcelain", "--", "tdmpc2"], text=True):
        raise RuntimeError("Upstream TD-MPC2 source is modified")
    sys.path.insert(0, str(UPSTREAM / "tdmpc2"))
    from common.buffer import Buffer
    from omegaconf import OmegaConf
    from tdmpc2 import TDMPC2

    cfg = OmegaConf.load(UPSTREAM / "tdmpc2/config.yaml")
    channels = 9 if native_pixels else 18
    cfg.merge_with(dict(obs="rgb", obs_shape={"rgb": [channels, 64, 64]}, action_dim=action_dim, task_dim=0,
                        multitask=False, episodic=False, compile=False, batch_size=batch,
                        episode_length=typical_length, steps=steps,
                        bin_size=(cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)))
    agent = TDMPC2(cfg)
    if not native_pixels:
        encoder = CameraJointEncoder(agent.model._encoder["rgb"], cfg.latent_dim).cuda()
        agent.model._encoder["rgb"] = encoder
        agent.optim.param_groups[0]["params"].extend(encoder.fusion.parameters())
    buffer_cfg = cfg.copy()
    buffer_cfg.steps = rows
    buffer_cfg.buffer_size = rows
    return agent, Buffer(buffer_cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1723)
    parser.add_argument("--native-pixels", action="store_true",
                        help="Use the unmodified upstream RGB encoder with one workspace camera.")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    dataset = ROOT / "outputs/task1_rig2"
    pixels = ROOT / "outputs/task1_tdmpc2_rig2_cache"
    index = json.loads((dataset / "index.json").read_text())
    train = [x for x in index if x["split"] == "train"]
    held_out = {x["layout_id"] for x in index if x["split"] != "train"}
    assert train and not (held_out & {x["layout_id"] for x in train})
    lengths = [x["frames"] for x in train]
    agent, replay = upstream_agent(args.updates, args.batch, sum(lengths), int(np.median(lengths))-1,
                                   native_pixels=args.native_pixels)
    args.run.mkdir(parents=True, exist_ok=False)
    positives = 0
    for entry in train:
        td, count = episode(entry, dataset, pixels, native_pixels=args.native_pixels)
        assert len(td) == entry["frames"]
        positives += count
        replay.add(td)
    batch = replay.sample()
    assert batch[4] is None
    if args.native_pixels:
        assert isinstance(batch[0], torch.Tensor) and batch[0].shape == (4, args.batch, 9, 64, 64)
    else:
        assert set(batch[0].keys()) == {"rgb", "joints"}
        assert batch[0]["rgb"].shape == (4, args.batch, 18, 64, 64)
        assert batch[0]["joints"].shape == (4, args.batch, 9)
    assert all(torch.isfinite(x).all() for x in batch[1:4])
    params = sum(p.numel() for p in agent.model.parameters())
    protocol = dict(upstream=REVISION, method="offline archive with native replay and model updates",
                    source=str(dataset), pixels=str(pixels), seed=args.seed, updates=args.updates,
                    batch=args.batch, horizon=agent.cfg.horizon, model_parameters=params,
                    train_episodes=len(train), transitions=sum(lengths)-len(train),
                    positive_transitions=positives, train_ids=[x["episode_id"] for x in train],
                    held_out_layouts=sorted(held_out), native_pixels=args.native_pixels,
                    observation=["workspace RGB, three-frame stack"] if args.native_pixels
                    else ["two-camera RGB", "measured joints"],
                    actions="seven local joint increments and two finger targets",
                    reward="binary three-second unsupported hold")
    (args.run / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(f"{len(train)} episodes, {protocol['transitions']} transitions, {positives} reward-positive", flush=True)
    with (args.run / "metrics.jsonl").open("w") as log:
        for step in range(1, args.updates + 1):
            metrics = {k: float(v) for k, v in agent.update(replay).items()}
            if not np.isfinite(list(metrics.values())).all():
                raise RuntimeError(f"Nonfinite update at {step}")
            if step == 1 or step % 100 == 0 or step == args.updates:
                row = dict(update=step, **metrics)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(step, round(metrics["total_loss"], 6), flush=True)
    agent.save(str(args.run / "final.pt"))
    agent.load(str(args.run / "final.pt"))
    agent.model.eval()
    with torch.no_grad():
        state = batch[0][0, 0].cpu()
        action = agent.act(state, t0=True, eval_mode=True)
        assert action.shape == (9,) and torch.isfinite(action).all()
    (args.run / "complete.json").write_text(json.dumps(dict(updates=args.updates, reload_and_plan=True), indent=2))


if __name__ == "__main__":
    main()
