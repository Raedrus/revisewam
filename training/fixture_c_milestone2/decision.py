"""Capture receipt checks and frozen pre-pickup choices."""
import cv2
import torch

from training.fixture_b_zeroshot.common import START_FILES, atomic_write
from training.fixture_b_zeroshot.decide import rgb_rules
from training.fixture_b_zeroshot.diagnose_archived import (
    COMMANDS, SEEDS, choices, load_models, score_sensors, start_batch,
)

from .protocol import OUT, confirmation, digest, read, seal, verify, verify_precommit, write


def verify_start(job):
    folder = OUT / "starts" / job["scene_id"]
    hashes = read(folder / "receipt.json")
    if set(hashes) != set(START_FILES):
        raise ValueError(f"Incomplete common start {folder.name}")
    verify(folder, hashes)
    return folder


def seal_members(jobs):
    return ["decisions.json", "decisions-issued.json", "precommit.sha256.json",
            *[f"starts/{job['scene_id']}/receipt.json" for job in jobs]]


def verify_decisions(manifest):
    path = OUT / "decisions.sha256.json"
    hashes = read(path)
    jobs = confirmation(manifest)
    if set(hashes) != set(seal_members(jobs)):
        raise ValueError("Decision seal membership differs from confirmation split")
    verify(OUT, hashes)
    decisions = read(OUT / "decisions.json")
    if set(decisions["scenes"]) != {j["scene_id"] for j in jobs}:
        raise ValueError("Decision payload membership mismatch")
    return digest(path), decisions["scenes"]


def decide():
    manifest = verify_precommit()
    jobs = confirmation(manifest)
    if (OUT / "audit/attempts").exists():
        raise ValueError("Attempts already exist before decision issuance")
    starts = {j["scene_id"]: verify_start(j) for j in jobs}
    write(OUT / "decisions-issued.json", {"split": "confirmation", "scene_count": len(starts)})
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    models = {seed: load_models(seed) for seed in SEEDS}
    result = {}
    for job in jobs:
        scene = job["scene_id"]
        start = starts[scene]
        batch = start_batch(start, job["carry_goal_pose"])
        scores = {}
        for seed, model in models.items():
            forecast, _ = score_sensors(model, batch)
            scores[str(seed)] = {m: p | {"choices": choices(p)} for m, p in forecast.items()}
        result[scene] = dict(seeds=scores, references=rgb_rules(start))
    atomic_write(OUT / "decisions.json", dict(commands_mm=COMMANDS, primary="weighted", scenes=result))
    atomic_write(OUT / "decisions.sha256.json", seal(OUT, seal_members(jobs)))
    verify_decisions(manifest)
    print(f"Sealed decisions for {len(jobs)} confirmation scenes.", flush=True)
