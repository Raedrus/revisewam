"""Only the production nest, hand and measured finger inputs enter seating models."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from training.world_model.dataset import WRIST_HAND_CROP_FRAC, _finger_features_seq, _load_rgb

from .protocol import read


@dataclass(frozen=True)
class Observation:
    nest: torch.Tensor
    wrist: torch.Tensor
    fingers: torch.Tensor


def load_observation(folder: Path) -> Observation:
    with np.load(folder / "encoders.npz", allow_pickle=False) as enc:
        hist = enc["q_arrival_hist"]
    if hist.shape != (4, 9) or hist.dtype != np.float32 or not np.isfinite(hist).all():
        raise ValueError(f"Expected four consecutive measured joint/finger ticks in {folder}")
    return Observation(
        torch.from_numpy(_load_rgb(folder / "prepickup-nest-crop.png")),
        torch.from_numpy(_load_rgb(folder / "arrival-wrist.png", WRIST_HAND_CROP_FRAC)),
        torch.from_numpy(_finger_features_seq(hist)),
    )


def seat_label(folder: Path):
    publication = read(folder / "labels.json")
    if set(publication) != {"visual_seat"} or publication["visual_seat"] not in ("seated", "missed", "unknown"):
        raise ValueError(f"Invalid public seating label in {folder}")
    return {"seated": 1, "missed": 0, "unknown": None}[publication["visual_seat"]]
