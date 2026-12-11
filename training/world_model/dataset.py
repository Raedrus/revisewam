"""Strictly sensor-only PyTorch datasets matching the shared mini-pilot / Pool A / Pool B contract.

Structural zero-leakage guarantees:
- NEVER opens audit_meta.json, settled-*.png, or any held_offset numeric field.
- Reads ONLY whitelisted public sensor/command fields from record.json, encoders.npz,
  labels.json, and raw RGB frames.
- Enforces strict group-level train/val splitting by session_group (Pool A) or
  matched_hold_group (Pool B).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_SIZE = 128
# Hand/jaw-only crop on 1280x960 symmetric_v2 wrist RGB: resolves all holds (-36..+32 mm)
# via the tab edge inside the black finger pads while strictly excluding the rack/lip below y=0.58.
WRIST_HAND_CROP_FRAC = (0.30, 0.32, 0.70, 0.56)
# Wider pre-pickup start-wrist crop covering open jaws and nearby pickup table zone.
WRIST_START_CROP_FRAC = (0.15, 0.30, 0.85, 0.90)
# Pickup-zone crop on 1280x960 front_high_72 workspace RGB covering TAB_START + stop zone.
PICKUP_WS_CROP_FRAC = (260.0 / 1280.0, 260.0 / 960.0, 620.0 / 1280.0, 620.0 / 960.0)
GRASP_SCALE_MM = 32.0

_POOL_A_WHITELIST = frozenset(
    {"trial_id", "session_group", "grasp_offset_mm", "carry_goal_pose", "lifted_encoder", "arrived_encoder"}
)
_POOL_B_WHITELIST = frozenset(
    {"trial_id", "matched_hold_group", "carry_goal_pose", "arrived_encoder"}
)
_EVAL_WHITELIST = frozenset(
    {"trial_id", "scene_group", "grasp_offset_mm", "carry_goal_pose", "lifted_encoder", "arrived_encoder"}
)


def _read_whitelisted_json(path: Path, allowed: frozenset) -> dict:
    raw = json.loads(path.read_text())
    return {k: raw[k] for k in allowed if k in raw}


def _load_rgb(
    path: Path,
    crop_frac: Optional[Tuple[float, float, float, float]] = None,
    size: int = IMG_SIZE,
) -> np.ndarray:
    """Load RGB image as float32 CHW in [0, 1], with optional fractional (x0, y0, x1, y1) crop."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if crop_frac is not None:
        x0 = max(0, min(w - 1, int(round(crop_frac[0] * w))))
        y0 = max(0, min(h - 1, int(round(crop_frac[1] * h))))
        x1 = max(x0 + 1, min(w, int(round(crop_frac[2] * w))))
        y1 = max(y0 + 1, min(h, int(round(crop_frac[3] * h))))
        rgb = rgb[y0:y1, x0:x1]
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))


def _augment_rgb(img_chw: np.ndarray, rng: np.random.Generator, *, strong_color_scale: bool = False) -> np.ndarray:
    """Label-preserving photometric and small spatial/scale augmentation."""
    out = img_chw.copy()
    if strong_color_scale:
        gain = rng.uniform(0.88, 1.12, size=(3, 1, 1)).astype(np.float32)
        bias = rng.uniform(-0.04, 0.04, size=(3, 1, 1)).astype(np.float32)
        out = np.clip(out * gain + bias, 0.0, 1.0)
        scale = float(rng.uniform(0.93, 1.07))
    else:
        alpha = float(rng.uniform(0.94, 1.06))
        beta = float(rng.uniform(-0.03, 0.03))
        out = np.clip(out * alpha + beta, 0.0, 1.0)
        scale = 1.0
    dx = int(rng.integers(-3, 4))
    dy = int(rng.integers(-3, 4))
    if dx != 0 or dy != 0 or abs(scale - 1.0) > 1e-4:
        hwc = np.transpose(out, (1, 2, 0))
        h, w = hwc.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
        mat[0, 2] += float(dx)
        mat[1, 2] += float(dy)
        shifted = cv2.warpAffine(hwc, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        out = np.transpose(shifted, (2, 0, 1))
    return out.astype(np.float32)


def _finger_features_seq(q_hist: np.ndarray) -> np.ndarray:
    """Extract per-tick [q_7, q_8, q_7 + q_8] finger encoder features from (T, 9)."""
    q = np.asarray(q_hist, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    f7 = q[:, 7:8]
    f8 = q[:, 8:9]
    return np.concatenate([f7, f8, f7 + f8], axis=-1).astype(np.float32)


def _pad_or_trim_hist(q_hist: np.ndarray, length: int = 4) -> np.ndarray:
    q = np.asarray(q_hist, dtype=np.float32)
    if q.ndim == 1:
        q = np.repeat(q[None, :], length, axis=0)
    if q.shape[0] >= length:
        return q[-length:].astype(np.float32)
    pad = np.repeat(q[:1], length - q.shape[0], axis=0)
    return np.concatenate([pad, q], axis=0).astype(np.float32)


def group_split_ids(
    groups: Sequence[str],
    val_frac: float = 0.25,
    seed: int = 0,
) -> Tuple[Set[str], Set[str]]:
    """Deterministically partition unique group IDs into disjoint train and val sets."""
    uniq = sorted(set(groups))
    if len(uniq) <= 1:
        return set(uniq), set()
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(uniq))
    n_val = max(1, int(round(len(uniq) * val_frac)))
    if n_val >= len(uniq):
        n_val = len(uniq) - 1
    val_set = set(perm[:n_val])
    train_set = set(perm[n_val:])
    assert train_set.isdisjoint(val_set)
    return train_set, val_set


def _trial_dirs(root: Path) -> List[Path]:
    troot = root / "trials"
    base = troot if troot.is_dir() else root
    return sorted(p.parent for p in base.glob("*/record.json"))


class PoolADataset(Dataset):
    """Pool A upstream GRASP -> CARRY dataset (open tabletop, zero rack/seating labels)."""

    def __init__(
        self,
        root: str | Path,
        *,
        split_groups: Optional[Iterable[str]] = None,
        augment: bool = False,
        img_size: int = IMG_SIZE,
        pickup_crop_frac: Tuple[float, float, float, float] = PICKUP_WS_CROP_FRAC,
        wrist_crop_frac: Tuple[float, float, float, float] = WRIST_HAND_CROP_FRAC,
        seed: int = 0,
    ):
        self.root = Path(root)
        self.augment = augment
        self.img_size = img_size
        self.pickup_crop_frac = pickup_crop_frac
        self.wrist_crop_frac = wrist_crop_frac
        self._rng = np.random.default_rng(seed)
        allowed_groups = None if split_groups is None else set(split_groups)

        self.entries: List[Tuple[Path, dict]] = []
        for tdir in _trial_dirs(self.root):
            rec = _read_whitelisted_json(tdir / "record.json", _POOL_A_WHITELIST)
            grp = str(rec.get("session_group", rec["trial_id"]))
            if allowed_groups is not None and grp not in allowed_groups:
                continue
            self.entries.append((tdir, rec))

    @property
    def groups(self) -> List[str]:
        return [str(rec.get("session_group", rec["trial_id"])) for _, rec in self.entries]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        tdir, rec = self.entries[idx]
        enc = np.load(tdir / "encoders.npz")
        q_start = np.asarray(enc["q_start"], dtype=np.float32)
        q_lift = np.asarray(enc["q_lift"], dtype=np.float32)
        q_arr_hist = _pad_or_trim_hist(enc["q_arrival_hist"], 4)
        tip_start = np.asarray(enc["tip_start"], dtype=np.float32)
        tip_lift = np.asarray(enc["tip_lift"], dtype=np.float32)
        tip_arr = np.asarray(enc["tip_arrival"], dtype=np.float32)

        ws_pickup = _load_rgb(tdir / "start-workspace.png", self.pickup_crop_frac, self.img_size)
        wr_start = _load_rgb(tdir / "start-wrist.png", WRIST_START_CROP_FRAC, self.img_size)
        wr_lift = _load_rgb(tdir / "lift-wrist.png", self.wrist_crop_frac, self.img_size)
        ws_arr = _load_rgb(tdir / "arrival-workspace.png", None, self.img_size)
        wr_arr = _load_rgb(tdir / "arrival-wrist.png", self.wrist_crop_frac, self.img_size)

        if self.augment:
            ws_pickup = _augment_rgb(ws_pickup, self._rng)
            wr_start = _augment_rgb(wr_start, self._rng)
            wr_lift = _augment_rgb(wr_lift, self._rng)
            ws_arr = _augment_rgb(ws_arr, self._rng)
            wr_arr = _augment_rgb(wr_arr, self._rng)

        finger_arr = _finger_features_seq(q_arr_hist)
        finger_lift = _finger_features_seq(q_lift)[0]
        gap_arr = np.array([float(q_arr_hist[-1, 7] + q_arr_hist[-1, 8])], dtype=np.float32)

        return {
            "trial_id": str(rec["trial_id"]),
            "session_group": str(rec.get("session_group", rec["trial_id"])),
            "ws_pickup": torch.from_numpy(ws_pickup),
            "wr_start": torch.from_numpy(wr_start),
            "wr_lift": torch.from_numpy(wr_lift),
            "ws_arr": torch.from_numpy(ws_arr),
            "wr_arr": torch.from_numpy(wr_arr),
            "q_start": torch.from_numpy(q_start),
            "q_lift": torch.from_numpy(q_lift),
            "q_arr_hist": torch.from_numpy(q_arr_hist),
            "tip_start": torch.from_numpy(tip_start),
            "tip_lift": torch.from_numpy(tip_lift),
            "tip_arr": torch.from_numpy(tip_arr),
            "finger_arr": torch.from_numpy(finger_arr),
            "finger_lift": torch.from_numpy(finger_lift),
            "gap_arr": torch.from_numpy(gap_arr),
            "grasp_cmd": torch.tensor([float(rec["grasp_offset_mm"]) / GRASP_SCALE_MM], dtype=torch.float32),
            "grasp_offset_mm": torch.tensor(float(rec["grasp_offset_mm"]), dtype=torch.float32),
            "carry_goal": torch.tensor(rec["carry_goal_pose"], dtype=torch.float32),
            "lifted": torch.tensor([1.0 if rec["lifted_encoder"] else 0.0], dtype=torch.float32),
            "arrived": torch.tensor([1.0 if rec["arrived_encoder"] else 0.0], dtype=torch.float32),
        }


class PoolBDataset(Dataset):
    """Pool B downstream PLACE practice on Fixture A (zero pickup images or grasp commands)."""

    def __init__(
        self,
        root: str | Path,
        *,
        split_groups: Optional[Iterable[str]] = None,
        augment: bool = False,
        include_unknown: bool = False,
        img_size: int = IMG_SIZE,
        wrist_crop_frac: Tuple[float, float, float, float] = WRIST_HAND_CROP_FRAC,
        seed: int = 0,
    ):
        self.root = Path(root)
        self.augment = augment
        self.img_size = img_size
        self.wrist_crop_frac = wrist_crop_frac
        self._rng = np.random.default_rng(seed)
        allowed_groups = None if split_groups is None else set(split_groups)

        self.entries: List[Tuple[Path, dict, str]] = []
        self.n_unknown_skipped = 0
        for tdir in _trial_dirs(self.root):
            rec = _read_whitelisted_json(tdir / "record.json", _POOL_B_WHITELIST)
            grp = str(rec.get("matched_hold_group", rec["trial_id"]))
            if allowed_groups is not None and grp not in allowed_groups:
                continue
            lbl_path = tdir / "labels.json"
            if not lbl_path.exists():
                continue
            seat_str = str(json.loads(lbl_path.read_text()).get("visual_seat", "unknown"))
            if seat_str not in ("seated", "missed"):
                if not include_unknown:
                    self.n_unknown_skipped += 1
                    continue
            self.entries.append((tdir, rec, seat_str))

    @property
    def groups(self) -> List[str]:
        return [str(rec.get("matched_hold_group", rec["trial_id"])) for _, rec, _ in self.entries]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        tdir, rec, seat_str = self.entries[idx]
        enc = np.load(tdir / "encoders.npz")
        q_arr_hist = _pad_or_trim_hist(enc["q_arrival_hist"], 4)
        tip_arr = np.asarray(enc["tip_arrival"], dtype=np.float32)

        nest_crop = _load_rgb(tdir / "prepickup-nest-crop.png", None, self.img_size)
        wr_arr = _load_rgb(tdir / "arrival-wrist.png", self.wrist_crop_frac, self.img_size)
        ws_arr = _load_rgb(tdir / "arrival-workspace.png", None, self.img_size)

        if self.augment:
            nest_crop = _augment_rgb(nest_crop, self._rng, strong_color_scale=True)
            wr_arr = _augment_rgb(wr_arr, self._rng, strong_color_scale=False)
            ws_arr = _augment_rgb(ws_arr, self._rng)

        finger_arr = _finger_features_seq(q_arr_hist)
        seat_val = 1.0 if seat_str == "seated" else (0.0 if seat_str == "missed" else -1.0)

        return {
            "trial_id": str(rec["trial_id"]),
            "matched_hold_group": str(rec.get("matched_hold_group", rec["trial_id"])),
            "nest_crop": torch.from_numpy(nest_crop),
            "wr_arr": torch.from_numpy(wr_arr),
            "ws_arr": torch.from_numpy(ws_arr),
            "q_arr_hist": torch.from_numpy(q_arr_hist),
            "tip_arr": torch.from_numpy(tip_arr),
            "finger_arr": torch.from_numpy(finger_arr),
            "carry_goal": torch.tensor(rec["carry_goal_pose"], dtype=torch.float32),
            "arrived": torch.tensor([1.0 if rec.get("arrived_encoder", True) else 0.0], dtype=torch.float32),
            "seat_label": torch.tensor([seat_val], dtype=torch.float32),
            "seat_str": seat_str,
        }


class EndToEndEvalDataset(Dataset):
    """Sealed pre-pickup inference & post-hoc diagnostic loader for Fixture B / C."""

    def __init__(
        self,
        root: str | Path,
        *,
        include_outcomes: bool = False,
        img_size: int = IMG_SIZE,
        pickup_crop_frac: Tuple[float, float, float, float] = PICKUP_WS_CROP_FRAC,
        wrist_crop_frac: Tuple[float, float, float, float] = WRIST_HAND_CROP_FRAC,
    ):
        self.root = Path(root)
        self.include_outcomes = include_outcomes
        self.img_size = img_size
        self.pickup_crop_frac = pickup_crop_frac
        self.wrist_crop_frac = wrist_crop_frac
        self.entries: List[Tuple[Path, dict]] = []
        for tdir in _trial_dirs(self.root):
            rec = _read_whitelisted_json(tdir / "record.json", _EVAL_WHITELIST)
            self.entries.append((tdir, rec))

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        tdir, rec = self.entries[idx]
        enc = np.load(tdir / "encoders.npz")
        q_start = np.asarray(enc["q_start"], dtype=np.float32)
        tip_start = np.asarray(enc["tip_start"], dtype=np.float32)

        item: Dict[str, torch.Tensor | str] = {
            "trial_id": str(rec["trial_id"]),
            "scene_group": str(rec.get("scene_group", rec["trial_id"])),
            "ws_pickup": torch.from_numpy(_load_rgb(tdir / "start-workspace.png", self.pickup_crop_frac, self.img_size)),
            "wr_start": torch.from_numpy(_load_rgb(tdir / "start-wrist.png", WRIST_START_CROP_FRAC, self.img_size)),
            "nest_crop": torch.from_numpy(_load_rgb(tdir / "prepickup-nest-crop.png", None, self.img_size)),
            "q_start": torch.from_numpy(q_start),
            "tip_start": torch.from_numpy(tip_start),
            "grasp_cmd": torch.tensor([float(rec["grasp_offset_mm"]) / GRASP_SCALE_MM], dtype=torch.float32),
            "grasp_offset_mm": torch.tensor(float(rec["grasp_offset_mm"]), dtype=torch.float32),
            "carry_goal": torch.tensor(rec["carry_goal_pose"], dtype=torch.float32),
        }
        if self.include_outcomes:
            q_lift = np.asarray(enc["q_lift"], dtype=np.float32)
            q_arr_hist = _pad_or_trim_hist(enc["q_arrival_hist"], 4)
            tip_lift = np.asarray(enc["tip_lift"], dtype=np.float32)
            tip_arr = np.asarray(enc["tip_arrival"], dtype=np.float32)
            lbl_path = tdir / "labels.json"
            seat_str = str(json.loads(lbl_path.read_text()).get("visual_seat", "unknown")) if lbl_path.exists() else "unknown"
            seat_val = 1.0 if seat_str == "seated" else (0.0 if seat_str == "missed" else -1.0)
            item.update(
                {
                    "wr_lift": torch.from_numpy(_load_rgb(tdir / "lift-wrist.png", self.wrist_crop_frac, self.img_size)),
                    "wr_arr": torch.from_numpy(_load_rgb(tdir / "arrival-wrist.png", self.wrist_crop_frac, self.img_size)),
                    "ws_arr": torch.from_numpy(_load_rgb(tdir / "arrival-workspace.png", None, self.img_size)),
                    "q_lift": torch.from_numpy(q_lift),
                    "q_arr_hist": torch.from_numpy(q_arr_hist),
                    "tip_lift": torch.from_numpy(tip_lift),
                    "tip_arr": torch.from_numpy(tip_arr),
                    "finger_lift": torch.from_numpy(_finger_features_seq(q_lift)[0]),
                    "finger_arr": torch.from_numpy(_finger_features_seq(q_arr_hist)),
                    "seat_label": torch.tensor([seat_val], dtype=torch.float32),
                    "seat_str": seat_str,
                }
            )
        return item
