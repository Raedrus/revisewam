"""Visibility checks only. Never load arrivals, outcomes or new study images."""
from collections import defaultdict
import json
from pathlib import Path

import pytest
import torch

from training.revision_clearance.vision import STROKE_MM, clearance_mm, feature
from training.world_model.dataset import _load_rgb, PICKUP_WS_CROP_FRAC

OUTPUTS = Path(__file__).resolve().parents[3] / "outputs"


def _crop(folder):
    return torch.from_numpy(_load_rgb(folder / "start-workspace.png", PICKUP_WS_CROP_FRAC))


def test_published_training_visibility():
    pool = OUTPUTS / "pool-a-v1"
    membership = OUTPUTS / "breakaway-hold-repair-v3/models/pool-a-membership.json"
    train = json.loads(membership.read_text())["trial_ids"]["train"]
    assert len(set(train)) == len(train) == 144
    # Resolve the membership before any image read. Only join condition tags
    # after measurement, to report coverage under the historical protocol.
    measured = {}
    for tid in train:
        crop = _crop(pool / "trials" / tid)
        gap = clearance_mm(crop)
        assert feature(crop) == min(1., max(0., gap / STROKE_MM))
        measured[tid] = gap
    groups = defaultdict(list)
    for session in json.loads((pool / "audit/jobs.json").read_text()):
        if session["split"] == "train":
            for job in session["jobs"]:
                groups[job["side"], job["stop_condition"]].append(measured.pop(job["trial_id"]))
    assert not measured
    for side in ("left", "right"):
        assert [len(groups[side, tag]) for tag in ("free", "stop_close", "stop_far")] == [24]*3
        assert set(groups[side, "free"]) == {STROKE_MM}
        assert max(groups[side, "stop_close"]) < STROKE_MM
        assert min(groups[side, "stop_far"]) > STROKE_MM


@pytest.mark.parametrize("tag", ["guide", "coverage"])
def test_historical_development_visibility(tag):
    root = OUTPUTS / f"revision-study-{tag}-dev-20261212-v1"
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["split"] == "development"
    groups = defaultdict(list)
    for job in manifest["scenes"]:
        gap = clearance_mm(_crop(root / "starts" / job["scene_id"]))
        groups[job["side"]].append(gap)
        if tag == "guide" and job["side"] == "left":
            groups[job["layout"]].append(gap)
    assert len(groups["left"]) == len(groups["right"]) == 6
    assert set(groups["right"]) == {STROKE_MM}
    if tag == "guide":
        assert len(groups["long"]) == len(groups["short"]) == 3
        assert max(groups["long"]) < min(groups["short"])
    else:
        assert all(0 < v < STROKE_MM for v in groups["left"])


@pytest.mark.parametrize("bad", [
    torch.zeros(128, 128, 3), torch.zeros(3, 128, 128, dtype=torch.float64),
    torch.full((3, 128, 128), float("nan")), torch.full((3, 128, 128), 1.1),
    torch.zeros(3, 128, 128),
])
def test_invalid_rgb(bad):
    with pytest.raises(ValueError):
        clearance_mm(bad)


def test_occlusion_does_not_imply_free_travel():
    # A synthetic tab-shaped patch on a black, unreadable corridor.
    crop = torch.zeros(3, 128, 128)
    crop[:, 42:96, 55:69] = torch.tensor([.91, .75, .55])[:, None, None]
    with pytest.raises(ValueError, match="corridor"):
        clearance_mm(crop)
    crop[:, 42:96, 15:29] = crop[:, 42:96, 55:69]
    with pytest.raises(ValueError, match="ambiguous"):
        clearance_mm(crop)
