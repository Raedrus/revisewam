"""Use the sealed models with synthetic sensor arrays only. No trial reads or writes."""

from contextlib import nullcontext
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from training.fixture_b_zeroshot.diagnose_archived import arrival_batch, start_batch
from training.revision_stage2 import predict as api
from training.revision_study.contracts import COMMANDS, load_start
from training.revision_study.decide import rank, score

START = Path("synthetic-start")
GOAL = [0.34, -0.115, 0.0]
TRIALS = [Path(f"synthetic-{mm}") for mm in COMMANDS]


def _legacy_parity(actual, expected):
    # The historical stack layout and the pilot's expanded views may use
    # different float32 convolution reductions. Decisions must agree exactly.
    assert actual.keys() == expected.keys()
    for k in expected:
        if k in ("commands_mm", "choices"):
            assert actual[k] == expected[k]
        else:
            np.testing.assert_allclose(actual[k], expected[k], rtol=0, atol=5e-6)


@pytest.fixture(scope="module")
def panel():
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield api.load_panel()
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def sensors(monkeypatch, panel):
    rng = np.random.default_rng(22)
    pictures = {START / name: rng.integers(0, 256, (256, 384, 3), dtype=np.uint8)
                for name in ("start-workspace.png", "start-wrist.png", "prepickup-nest-crop.png")}
    readings = {START / "encoders.npz": dict(q_start=rng.random(9, dtype=np.float32),
                                            tip_start=rng.random(3, dtype=np.float32))}

    def load(path, allow_pickle):
        assert allow_pickle is False
        return nullcontext(readings[Path(path)])

    monkeypatch.setattr(np, "load", load)
    monkeypatch.setattr(cv2, "imread", lambda path, *args: pictures[Path(path)])

    def add_arrivals():
        for folder in TRIALS:
            pictures[folder / "arrival-wrist.png"] = rng.integers(0, 256, (256, 384, 3), dtype=np.uint8)
            readings[folder / "encoders.npz"] = {"q_arrival_hist": rng.random((4, 9), dtype=np.float32)}
        return readings

    return add_arrivals


@torch.no_grad()
def test_start_only_parity(panel, sensors):
    prediction = api.predict(panel, START, GOAL)
    assert json.loads(json.dumps(prediction, allow_nan=False)) == prediction
    assert set(prediction["seeds"]) == {"0", "1", "2"}
    start = load_start(START, GOAL, START)
    batch = start_batch(START, GOAL)
    for seed, entry in panel.items():
        arms = prediction["seeds"][str(seed)]
        assert set(arms) == {"structured", "direct", "direct_aux", "incumbent"}
        for arm in ("structured", "direct", "direct_aux"):
            expected = score(start, entry.models[arm], entry.teacher, arm)
            assert expected == {k: arms[arm][k] for k in expected}
        ws, wr, q, tip, cmd, goal, nest = (batch[k] for k in (
            "ws_pickup", "wr_start", "q_start", "tip_start", "grasp_cmd", "carry_goal", "nest_crop"))
        teacher = entry.teacher
        z = teacher.base.encode_start(ws, wr, q, tip)
        roll = teacher.base.rollout(z, cmd, goal)
        lift, arrival = (roll[k].sigmoid().flatten() for k in ("logit_lift", "logit_arr"))
        grip = entry.models["incumbent"].rollout(ws, wr, q, z, roll["z_lift"], cmd, goal)["c_arr_hat"]
        expected = rank(COMMANDS, lift * arrival, teacher.head(grip, nest))
        _legacy_parity(arms["incumbent"], expected | dict(
            code=grip.tolist(), lift=lift.tolist(), arrival=arrival.tolist()))
        for row in arms.values():
            for field in ("lift", "arrival", "transport"):
                assert row[field] == arms["structured"][field]
        entry.assert_frozen()
    sensors()
    assert api.predict(panel, START, GOAL) == prediction


@torch.no_grad()
def test_arrival_substitution(panel, sensors):
    prediction = api.predict(panel, START, GOAL)
    with pytest.raises(ValueError, match="distinct"):
        api.observed(panel, START, GOAL, TRIALS[:2] + TRIALS[:1], prediction)
    with pytest.raises(ValueError, match="replay"):
        api.observed(panel, START, GOAL, TRIALS, {})
    readings = sensors()
    result = api.observed(panel, START, GOAL, TRIALS, prediction)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    nest = start_batch(START, GOAL)["nest_crop"]
    for seed, entry in panel.items():
        teacher = entry.teacher
        code = teacher.reader(*arrival_batch(TRIALS))
        transport = torch.tensor(prediction["seeds"][str(seed)]["structured"]["transport"])
        expected = rank(COMMANDS, transport, teacher.head(code, nest))
        _legacy_parity(result[str(seed)], expected | {"code": code.tolist()})
        assert result[str(seed)]["transport"] == transport.tolist()
    readings[TRIALS[0] / "encoders.npz"]["q_arrival_hist"] = np.zeros((3, 9))
    with pytest.raises(ValueError, match="Four measured"):
        api.observed(panel, START, GOAL, TRIALS, prediction)


def test_mutation_and_seal_rejected(panel, sensors, monkeypatch):
    monkeypatch.setattr(api, "PILOT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="seal"):
        api.load_panel()
    with monkeypatch.context() as patch:
        patch.setitem(panel[0].models, "direct", panel[1].models["direct"])
        with pytest.raises(RuntimeError, match="Changed"):
            api.predict(panel, START, GOAL)
