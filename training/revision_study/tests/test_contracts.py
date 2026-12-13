from dataclasses import replace
from itertools import product
import shutil

import numpy as np
import pytest
import torch

from training.revision_study.contracts import COMMANDS, command, load_start, load_supervision
from training.revision_study.decide import rank, score
from training.revision_study.evaluate import Execution, panel_counts
from training.revision_study.receipts import write, verify
from training.revision_study.registry import ROOT, load_teacher
from training.revision_study.students import make_student

# Public training examples from the historical split. No test scenes.
P = ROOT / "outputs/pool-a-v1/trials/0a473d1942348d700e31"
N = ROOT / "outputs/breakaway-hold-repair-v3/deep_train/trials/5b1276c707b53e50c857"
GOAL = (0.34, 0.115, 0.0)


def test_cutoff(tmp_path):
    for src, names in ((P, ["start-workspace.png", "start-wrist.png"]), (N, ["prepickup-nest-crop.png"])):
        for name in names:
            shutil.copyfile(src / name, tmp_path / name)
    with np.load(P / "encoders.npz", allow_pickle=False) as x:
        np.savez(tmp_path / "encoders.npz", q_start=x["q_start"], tip_start=x["tip_start"])
    only = load_start(tmp_path, GOAL, tmp_path)
    with pytest.raises(TypeError):
        replace(only, visual_seat=1)
    with pytest.raises(ValueError):
        replace(only, wr_start=only.wr_start + 2)
    with pytest.raises(ValueError):
        load_supervision_empty(tmp_path)
    full = load_start(P, GOAL, N)
    teacher = load_teacher(0)
    for arm in ("structured", "direct", "direct_aux"):
        model = make_student(arm).eval()
        result = score(only, model, teacher, arm)
        assert result == score(full, model, teacher, arm)
        permuted = score(only, model, teacher, arm, (32, -12, 12))
        assert result["choices"] == permuted["choices"]
        torch.testing.assert_close(torch.tensor(result["weighted"]), torch.tensor(permuted["weighted"]),
                                   rtol=0, atol=1e-6)


def load_supervision_empty(folder):
    np.savez(folder / "encoders.npz", q_arrival_hist=np.empty((0, 9), dtype=np.float32))
    load_supervision(folder)


def test_reducer():
    assert command(-12).item() == -0.375
    with pytest.raises(ValueError):
        command(0)
    t = torch.ones(3)
    assert rank((32, 12, -12), t, t)["choices"] == dict(seat=-12, weighted=-12)
    result = rank((32, -12, 12), torch.tensor([0.1, 1., 0.3]), torch.tensor([3., 1., 2.]))
    assert result["choices"] == dict(seat=32, weighted=-12)
    for invalid in ((32, 32, -12), (32, 12)):
        with pytest.raises(ValueError):
            rank(invalid, t, t)
    with pytest.raises(ValueError):
        rank(COMMANDS, t, t * float("nan"))


def test_receipt(tmp_path):
    path = tmp_path / "branch.json"
    seal = {path.name: write(path, {"command": -12})}
    verify(tmp_path, seal)
    with pytest.raises(FileExistsError):
        write(path, {})
    path.write_text("{}")
    with pytest.raises(ValueError):
        verify(tmp_path, seal)


def test_counts_and_missing():
    axes = (["s"], ["structured", "direct"], [0, 1, 2])
    choices = {key: -12 for key in product(*axes)}
    rows = [Execution("s", mm, str(mm), False) for mm in COMMANDS]
    assert panel_counts(*axes, rows, choices) == dict(executions=3, all_failed=["s"], unresolved=[])
    with pytest.raises(ValueError):
        panel_counts(*axes, rows[:-1], choices)
    with pytest.raises(ValueError):
        panel_counts(*axes, rows, dict(list(choices.items())[1:]))
    rows[0] = replace(rows[0], seated=None)
    assert not panel_counts(*axes, rows, choices)["all_failed"]


def test_rollback():
    teacher = load_teacher(0)
    model = make_student("structured").eval()
    model.adapter.load_state_dict(torch.load(ROOT / "outputs/breakaway-hold-repair-v3/models/rvq-v3/adapter-seed-0.pt",
                                             map_location="cpu", weights_only=True)["adapter"])
    start = load_start(P, GOAL, N)
    previous = score(start, model, teacher, "structured")
    with torch.no_grad():
        next(teacher.reader.parameters()).add_(0.01)
    with pytest.raises(RuntimeError):
        teacher.assert_frozen()
    restored = load_teacher(0)
    assert restored.digest == teacher.digest
    assert previous == score(start, model, restored, "structured")


@torch.no_grad()
def test_archived_single_and_batched_references():
    """Compare to the historical A and B/C call shapes on a training-only input."""
    from training.breakaway_hold_repair_v3.pickup_policy import load_models
    from training.fixture_b_zeroshot.diagnose_archived import load_models as archived, score_sensors
    from training.revision_study.registry import V3

    start = load_start(P, GOAL, N)
    teacher = load_teacher(0)
    student = make_student("structured").eval()
    state = torch.load(ROOT / V3 / "models/rvq-v3/adapter-seed-0.pt", map_location="cpu", weights_only=True)
    student.adapter.load_state_dict(state["adapter"])
    base, models = load_models(0, "cpu")
    head, _, adapter = models["rvq-v3"]
    ws, wr, q, tip, goal, nest = (x[None] for x in (start.ws_pickup, start.wr_start, start.q_start,
                                                 start.tip_start, start.carry_goal, start.nest_crop))
    z = base.encode_start(ws, wr, q, tip)
    for mm in COMMANDS:
        cmd = command(mm)[None]
        roll = base.rollout(z, cmd, goal)
        args = (ws, wr, q, z, roll["z_lift"], cmd, goal)
        old = head(adapter.rollout(*args)["c_arr_hat"], nest)
        new = teacher.head(student(*args)["c_arr_hat"], nest)
        torch.testing.assert_close(old, new, atol=1e-6, rtol=0)
    batch = {key: getattr(start, key).repeat((3,) + (1,) * getattr(start, key).ndim)
             for key in start.__slots__}
    batch["grasp_cmd"] = torch.stack([command(mm) for mm in COMMANDS])
    reference, _ = score_sensors(archived(0), batch)
    actual = score(start, student, teacher, "structured")
    for mode in ("seat", "weighted"):
        np.testing.assert_allclose(actual[mode], reference["rvq-v3"][mode], rtol=0, atol=1e-6)
        assert actual["choices"][mode] == COMMANDS[int(np.argmax(reference["rvq-v3"][mode]))]
