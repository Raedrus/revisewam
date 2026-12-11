"""Lossless observation and transition logging for the Panda online trainer."""
import json
from pathlib import Path

import numpy as np


class OnlineRecording:
    """Write one independently readable directory for each completed episode."""

    def __init__(self, output, seed_steps, control_repeat):
        self.root = Path(output) / "recordings"
        self.root.mkdir()
        self.seed_steps = seed_steps
        self.control_repeat = control_repeat
        self.rgb = None

    def start(self, split, episode, eval_step, eval_round, start_training_step):
        assert self.rgb is None
        name = (f"train-{episode:04d}" if split == "train"
                else f"eval-{eval_round:02d}-step-{eval_step:07d}-layout-{episode:02d}")
        self.folder = self.root / name
        self.folder.mkdir()
        self.rgb = (self.folder / "workspace.rgb").open("wb", buffering=1024 * 1024)
        self.rgb_shape = None
        self.observations = []
        self.decisions = []
        self.split = split
        self.start_training_step = start_training_step

    def observation(self, image, obs):
        assert self.rgb is not None
        assert image.dtype == np.uint8 and image.ndim == 3 and image.shape[-1] == 3
        assert obs.shape == (9, 64, 64) and obs.dtype == np.uint8
        if self.rgb_shape is None:
            self.rgb_shape = image.shape
        assert self.rgb_shape == image.shape
        self.rgb.write(image.tobytes())
        self.observations.append(obs.copy())

    def transition(self, action, reward, done, training_steps, first_tick, last_tick):
        ordinal = len(self.decisions) + 1
        assert len(self.observations) == ordinal + 1
        assert (first_tick, last_tick) == (
            (ordinal - 1) * self.control_repeat + 1, ordinal * self.control_repeat)
        if self.split == "eval":
            source = "eval_mppi"
            upstream_step = None
        else:
            upstream_step = training_steps - 1
            source = "warmup_random" if upstream_step <= self.seed_steps else "train_mppi"
        self.decisions.append(dict(
            decision=ordinal, source=source, upstream_step_before=upstream_step,
            training_steps_after=training_steps, input_rgb_index=ordinal - 1,
            next_rgb_index=ordinal, first_motor_tick=first_tick, last_motor_tick=last_tick,
            action=action.tolist(), reward=reward.item(), done=done, terminated=False))

    @staticmethod
    def write_rows(path, rows):
        with path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")

    def finish(self, rows, summary):
        count = len(self.decisions)
        assert self.decisions[-1]["done"] and len(rows) == count * self.control_repeat + 1
        self.rgb.close()
        self.rgb = None
        obs = np.stack(self.observations)
        assert (self.folder / "workspace.rgb").stat().st_size == len(obs) * int(np.prod(self.rgb_shape))
        np.save(self.folder / "model-rgb.npy", obs, allow_pickle=False)
        self.write_rows(self.folder / "decisions.jsonl", self.decisions)
        self.write_rows(self.folder / "motor.jsonl", (
            dict(tick=i, joint_pos=row["joint_pos"], target=row.get("target"),
                 action=row.get("action"), reward=float(row["hold_reward"]) + row["approach_reward"] if i else None)
            for i, row in enumerate(rows)))
        self.write_rows(self.folder / "scoring.jsonl", (
            dict(tick=i, **{k: row[k] for k in ("cube_pos_m", "cube_pos_in_hand_m", "contact_substeps")},
                 shaping_reward=row.get("approach_reward"), hold_reward=row.get("hold_reward"))
            for i, row in enumerate(rows)))
        receipt = dict(schema=1, rgb_frames=len(obs), workspace_rgb_shape=list(self.rgb_shape),
            workspace_encoding="packed uint8 RGB", model_rgb_shape=list(obs.shape), model_encoding="numpy uint8 NCHW",
            motor_hz=30, motor_ticks=len(rows)-1, control_repeat=self.control_repeat,
            decisions=count, first_training_step=self.start_training_step, episode=summary)
        tmp = self.folder / "receipt.tmp"
        tmp.write_text(json.dumps(receipt, indent=2) + "\n")
        tmp.replace(self.folder / "receipt.json")
