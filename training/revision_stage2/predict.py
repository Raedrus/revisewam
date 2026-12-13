"""Frozen CPU panel for fresh development starts and a separate hand substitution."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from training.fixture_b_zeroshot.decide import rgb_rules
from training.revision_study.contracts import COMMANDS, Hand, check, command, image, load_start
from training.revision_study.decide import rank
from training.revision_study.fit import ARMS, named_hashes
from training.revision_study.receipts import digest, verify
from training.revision_study.registry import ROOT, SEEDS, V3, Teacher, load_teacher
from training.revision_study.students import make_student
from training.world_model.dataset import WRIST_HAND_CROP_FRAC, _finger_features_seq
from training.world_model.models import GripTransitionAdapter

PILOT = ROOT / "outputs/revision-study-pilot-20261212-v1"
PILOT_SHA256 = "80c6ab9a722a4737f0be612c96c1d95c0671484bc5bfe2b10e8547d02fafac75"
REFERENCE_SOURCES = {
    "training/fixture_b_zeroshot/decide.py": "b6198fb070d1fd41af4a9c4e4438d47c6d571232cabee2d041684d2ae5ef7641",
    "training/fixture_b_zeroshot/diagnose_archived.py": "d89e9bcbc1df1173ac70ff2a2863e13ddc8cd5dd99251a364b2b9e7101d9e8bf",
}


@dataclass(frozen=True)
class SeedPanel:
    teacher: Teacher
    models: dict
    hashes: dict

    def assert_frozen(self):
        self.teacher.assert_frozen()
        if set(self.models) != {*ARMS, "incumbent"}:
            raise ValueError("Incomplete development panel")
        for arm, model in self.models.items():
            if (any(m.training for m in model.modules())
                    or any(p.requires_grad or p.grad is not None or p.device.type != "cpu"
                           for p in model.parameters())
                    or named_hashes(model) != self.hashes[arm]):
                raise RuntimeError(f"Changed or unfrozen panel model: {arm}")


def _read(path):
    return json.loads(path.read_text())


def _load_seed(seed, protocol, files):
    teacher = load_teacher(seed, device="cpu")
    root = PILOT / f"seed-{seed}"
    train = _read(root / "train.json")
    result = _read(root / "result.json")
    if (teacher.provenance != protocol["teacher_provenance"][seed]
            or not result["before"] == result["after"] == teacher.hashes()
            or (train["seed"], train["split"], train["epochs"], train["steps"], train["teacher_digest"])
            != (seed, "train", 45, protocol["steps_per_arm_seed"], teacher.digest)):
        raise ValueError(f"Pilot teacher or schedule mismatch for seed {seed}")

    models = {}
    for arm in ARMS:
        path = root / f"models/{arm}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        row = result["arms"][arm]
        if (row["model_sha256"] != files[str(path.relative_to(PILOT))]
                or not row["schedule"] == state["schedule"] == train["digest"]
                or not row["steps"] == state["updates"] == train["steps"]
                or (state["arm"], state["seed"], state["teacher_digest"]) != (arm, seed, teacher.digest)):
            raise ValueError(f"Endpoint mismatch for {arm}, seed {seed}")
        model = make_student(arm)
        model.load_state_dict(state["weights"], strict=True)
        if named_hashes(model) != row["final"]:
            raise ValueError(f"Endpoint tensor mismatch for {arm}, seed {seed}")
        models[arm] = model.eval().requires_grad_(False)

    # load_teacher verifies the v3 seals and adapter pairing for all seeds.
    path = ROOT / V3 / f"models/rvq-v3/adapter-seed-{seed}.pt"
    if digest(path) != teacher.provenance["adapter"]:
        raise ValueError("Incumbent adapter digest mismatch")
    incumbent = GripTransitionAdapter()
    incumbent.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["adapter"], strict=True)
    models["incumbent"] = incumbent.eval().requires_grad_(False)
    panel = SeedPanel(teacher, models, {k: named_hashes(m) for k, m in models.items()})
    panel.assert_frozen()
    return panel


def load_panel():
    """Verify the pinned pilot, parent gate, sources and all nine fixed endpoints."""
    if digest(PILOT / "complete.json") != PILOT_SHA256:
        raise ValueError("Pilot seal mismatch")
    receipt = _read(PILOT / "complete.json")
    verify(PILOT, receipt["files"])
    verify(ROOT, _read(PILOT / "sources.json"))
    verify(ROOT, REFERENCE_SOURCES)
    protocol = _read(PILOT / "protocol.json")
    gate = ROOT / f"outputs/revision-study-{protocol['parent']}"
    if (receipt["stage"] != "pilot" or protocol["stage"] != "pilot"
            or tuple(protocol["arms"]) != ARMS or tuple(protocol["seeds"]) != SEEDS
            or protocol["sources"] != digest(PILOT / "sources.json")
            or protocol["parent_digest"] != digest(gate / "complete.json")):
        raise ValueError("Unexpected pilot protocol or parent")
    verify(gate, _read(gate / "complete.json")["files"])
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        return {s: _load_seed(s, protocol, receipt["files"]) for s in SEEDS}


def _score_seed(entry, start):
    entry.assert_frozen()
    teacher = entry.teacher
    ws, wr, q, tip, goal, nest = (t.expand(3, *t.shape) for t in (
        start.ws_pickup, start.wr_start, start.q_start, start.tip_start, start.carry_goal, start.nest_crop))
    cmd = torch.stack([command(mm) for mm in COMMANDS])
    z = teacher.base.encode_start(ws, wr, q, tip)
    base = teacher.base.rollout(z, cmd, goal)
    lift, arrival = (base[k].sigmoid().flatten() for k in ("logit_lift", "logit_arr"))
    args = (ws, wr, q, z, base["z_lift"], cmd, goal)
    scores = {}
    for arm, model in entry.models.items():
        if arm in ("structured", "incumbent"):
            out = model.rollout(*args) if arm == "incumbent" else model(*args)
            code = out["c_arr_hat"]
            check(code, (3, 4))
            logits = teacher.head(code, nest)
            details = {"code": code.tolist()}
        else:
            logits = model(*args, nest)["logit"].flatten()
            details = {}
        scores[arm] = rank(COMMANDS, lift * arrival, logits) | details | {
            "lift": lift.tolist(), "arrival": arrival.tolist()}
    return scores


@torch.no_grad()
def predict(panel, folder: Path, goal: list):
    """Read only the three public images and q_start/tip_start."""
    if set(panel) != set(SEEDS) or any(panel[s].teacher.seed != s for s in SEEDS):
        raise ValueError("Missing or mismatched seed")
    start = load_start(folder, goal, folder)
    return {"seeds": {str(s): _score_seed(panel[s], start) for s in SEEDS},
            "references": rgb_rules(folder)}


def _arrival(folder):
    with np.load(folder / "encoders.npz", allow_pickle=False) as enc:
        history = enc["q_arrival_hist"]
        if history.ndim != 2 or history.shape[1] != 9 or len(history) < 4:
            raise ValueError("Four measured arrival ticks required")
        fingers = torch.from_numpy(_finger_features_seq(history[-4:]))
    return Hand(image(folder / "arrival-wrist.png", WRIST_HAND_CROP_FRAC), fingers)


@torch.no_grad()
def observed(panel, folder: Path, goal: list, trial_dirs: list[Path], prediction: dict):
    """Substitute real arrival hands. Caller joins trial identities in COMMANDS order."""
    if len(trial_dirs) != 3 or len({p.resolve() for p in trial_dirs}) != 3:
        raise ValueError("Three distinct ordered arrival trials required")
    if predict(panel, folder, goal) != prediction:
        raise ValueError("Issued scores disagree with start-only replay")
    nest = image(folder / "prepickup-nest-crop.png").expand(3, -1, -1, -1)
    hands = [_arrival(p) for p in trial_dirs]
    wrist = torch.stack([h.wrist for h in hands])
    fingers = torch.stack([h.fingers for h in hands])
    scores = {}
    for seed in SEEDS:
        teacher = panel[seed].teacher
        code = teacher.reader(wrist, fingers)
        check(code, (3, 4))
        transport = torch.tensor(prediction["seeds"][str(seed)]["structured"]["transport"], dtype=torch.float32)
        scores[str(seed)] = rank(COMMANDS, transport, teacher.head(code, nest)) | {"code": code.tolist()}
        panel[seed].assert_frozen()
    return scores
