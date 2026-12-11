from dataclasses import fields

import cv2
import numpy as np
import pytest

from .adapter import AdjustableA, GuideReversalA, positions
from .observations import Observation, load_observation
from .protocol import (COUNTS, ORIGINAL, check_design, check_disjoint, check_practice_geometry,
                       design, read)
from .ranking import reversal_score


def test_adapter_commands_share_pose(monkeypatch):
    from . import adapter
    from types import SimpleNamespace
    import sys

    collider, visual = {}, {}
    monkeypatch.setitem(sys.modules, "pxr", SimpleNamespace(Gf=SimpleNamespace(Vec3d=lambda *xyz: xyz)))
    monkeypatch.setattr(adapter, "write_pose", lambda part, xyz, **_: collider.update({part: xyz}))
    monkeypatch.setattr(sys.modules["adjustable"], "write_pose", adapter.write_pose)
    fixture = GuideReversalA.__new__(GuideReversalA)
    fixture.cy = .115
    fixture.parts = {}
    for name, y, z in [
        ("GuideFarL", -.0165, .0125), ("GuideFarR", .0165, .0125),
        ("GuideNearL", -.0165, .0125), ("GuideNearR", .0165, .0125),
        ("LipPost", .023, .019), ("LipLedge", .021, .033),
    ]:
        def set_pose(xyz, part=name):
            visual[part] = xyz
        fixture.parts[name] = (name, SimpleNamespace(Set=set_pose), y, z)
    asymmetric = fixture.move(32, 24, 35)
    assert collider == visual == asymmetric
    assert asymmetric["GuideFarL"][0] == asymmetric["GuideFarR"][0] == .340 - .024
    assert asymmetric["GuideNearL"][0] == asymmetric["GuideNearR"][0] == .340 + .035
    assert asymmetric["LipLedge"][0] == asymmetric["LipPost"][0] == .340 + .032
    for magnitude in (24, 27, 35):
        symmetric = positions(fixture.parts, fixture.cy, 32, magnitude, magnitude)
        AdjustableA.move(fixture, 32, magnitude)
        assert collider == visual == symmetric


def test_manifests():
    selection = dict(lip_x_mm=32, comparison=["OO", "IO"])
    plans = {stage: design(stage, selection) for stage in COUNTS}
    original = read(ORIGINAL / "audit/jobs.json")
    for stage, sessions in plans.items():
        check_design(stage, sessions, selection)
    check_disjoint(original, *plans.values())
    check_practice_geometry(plans, original, 32)
    with pytest.raises(ValueError, match="Overlapping"):
        check_disjoint(plans["train"], plans["train"])
    with pytest.raises(ValueError, match="overlaps"):
        check_practice_geometry(dict(plans, locked=plans["development"]), original, 32)


def test_seating_input_allowlist(tmp_path):
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    for name in ("arrival-wrist.png", "prepickup-nest-crop.png"):
        assert cv2.imwrite(str(tmp_path / name), image)
    np.savez(tmp_path / "encoders.npz", q_arrival_hist=np.zeros((4, 9), np.float32), geometry=np.ones(3))
    (tmp_path / "record.json").write_text("invalid bookkeeping that must never be opened")
    observed = load_observation(tmp_path)
    assert {field.name for field in fields(Observation)} == {"nest", "wrist", "fingers"}
    assert observed.fingers.shape == (4, 3)
    assert observed.nest.shape == observed.wrist.shape == (3, 128, 128)


def test_ties_and_unchanged_order_fail():
    assert reversal_score([[.22, .33], [.28, .31]]) == 1
    assert reversal_score([[.22, .33], [.28, 0]]) == 0
    assert reversal_score([[.22, -.33], [.28, -.31]]) == 0
    assert reversal_score([[.22, .33], [.28, float("nan")]]) == 0
