"""§14.1. No trial identifiers, diagnostic metadata or future fields in a start."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from training.world_model.dataset import (
    GRASP_SCALE_MM, PICKUP_WS_CROP_FRAC, WRIST_START_CROP_FRAC,
    WRIST_HAND_CROP_FRAC, _finger_features_seq, _load_rgb, _pad_or_trim_hist,
)

COMMANDS = (-12, 12, 32)
GOALS = ((0.34, -0.115, 0.0), (0.34, 0.115, 0.0))
RGB = (3, 128, 128)


def check(t, shape, *, unit=False):
    if (not isinstance(t, Tensor) or t.dtype != torch.float32 or tuple(t.shape) != shape
            or not torch.isfinite(t).all() or (unit and (t.min() < 0 or t.max() > 1))):
        raise ValueError(f"Expected finite float32 {shape}, unit range={unit}")


def command(offset_mm):
    if offset_mm not in COMMANDS or GRASP_SCALE_MM != 32.0:
        raise ValueError("Unknown public offset or scale")
    return torch.tensor([offset_mm / GRASP_SCALE_MM], dtype=torch.float32)


@dataclass(frozen=True, slots=True)
class Start:
    ws_pickup: Tensor
    wr_start: Tensor
    q_start: Tensor
    tip_start: Tensor
    carry_goal: Tensor
    nest_crop: Tensor

    def __post_init__(self):
        for image in (self.ws_pickup, self.wr_start, self.nest_crop):
            check(image, RGB, unit=True)
        check(self.q_start, (9,))
        check(self.tip_start, (3,))
        check(self.carry_goal, (3,))
        if not any(torch.equal(self.carry_goal, self.carry_goal.new_tensor(g)) for g in GOALS):
            raise ValueError("Unverified public goal")


@dataclass(frozen=True, slots=True)
class Hand:
    wrist: Tensor
    fingers: Tensor

    def __post_init__(self):
        check(self.wrist, RGB, unit=True)
        check(self.fingers, (4, 3))
        if not torch.equal(self.fingers[:, :2].sum(1), self.fingers[:, 2]):
            raise ValueError("Invalid finger sum")


@dataclass(frozen=True, slots=True)
class Lift:
    hand: Hand
    q: Tensor
    tip: Tensor

    def __post_init__(self):
        check(self.q, (9,))
        check(self.tip, (3,))


@dataclass(frozen=True, slots=True)
class TeacherCross:
    """Synthetic supervision only. Never an executed outcome."""
    code: Tensor
    logit: Tensor

    def __post_init__(self):
        check(self.code, (1, 4))
        check(self.logit, (1,))
        if self.code.requires_grad or self.logit.requires_grad:
            raise ValueError("Teacher output must be detached")


def image(path, crop=None):
    return torch.from_numpy(_load_rgb(path, crop))


def load_start(folder: Path, goal, nest: Path) -> Start:
    """Only start images and start arrays are accessed, even on a full recording."""
    with np.load(folder / "encoders.npz", allow_pickle=False) as enc:
        q, tip = (torch.as_tensor(enc[k], dtype=torch.float32) for k in ("q_start", "tip_start"))
    return Start(image(folder / "start-workspace.png", PICKUP_WS_CROP_FRAC),
                 image(folder / "start-wrist.png", WRIST_START_CROP_FRAC),
                 q, tip, torch.tensor(goal, dtype=torch.float32),
                 image(nest / "prepickup-nest-crop.png"))


def load_supervision(folder: Path) -> tuple[Hand, Lift]:
    """Training-only sensor path. Excludes terminal and placement labels."""
    with np.load(folder / "encoders.npz", allow_pickle=False) as enc:
        history = enc["q_arrival_hist"]
        if history.ndim != 2 or history.shape[1] != 9 or not len(history):
            raise ValueError("Missing measured arrival window")
        fingers = torch.from_numpy(_finger_features_seq(_pad_or_trim_hist(history, 4)))
        q, tip = (torch.as_tensor(enc[k], dtype=torch.float32) for k in ("q_lift", "tip_lift"))
    hand = Hand(image(folder / "arrival-wrist.png", WRIST_HAND_CROP_FRAC), fingers)
    lift = Hand(image(folder / "lift-wrist.png", WRIST_HAND_CROP_FRAC),
                torch.from_numpy(_finger_features_seq(q.numpy())).repeat(4, 1))
    return hand, Lift(lift, q, tip)
