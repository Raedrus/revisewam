"""Replay archived Fixture C grasp choices from start sensors on CPU."""
import cv2
import torch

from training.fixture_b_zeroshot.diagnose_archived import (
    SEEDS, choices, load_models, score_sensors, start_batch, verify_archives,
)
from training.fixture_c_milestone2.decision import verify_decisions, verify_start
from training.fixture_c_milestone2.protocol import confirmation, verify_precommit


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    verify_archives()
    manifest = verify_precommit()
    jobs = confirmation(manifest)
    _, sealed = verify_decisions(manifest)
    models = {seed: load_models(seed) for seed in SEEDS}
    matched = 0
    for job in jobs:
        scene = job["scene_id"]
        batch = start_batch(verify_start(job), job["carry_goal_pose"])
        for seed, model in models.items():
            scores, _ = score_sensors(model, batch)
            actual = choices(scores["rvq-v3"])["weighted"]
            expected = sealed[scene]["seeds"][str(seed)]["rvq-v3"]["choices"]["weighted"]
            if actual != expected:
                raise ValueError(f"{scene}, seed {seed}: expected {expected} mm, got {actual} mm")
            matched += 1
    print(f"Matched {matched} sealed grasp choices across {len(jobs)} archived scenes.")


if __name__ == "__main__":
    main()
