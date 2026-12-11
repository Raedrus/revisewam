"""Issue the one allowed set of fresh pre-pickup model and RGB choices."""
import cv2
import numpy as np
import torch

from training.rack_skills import workspace_camera

from .common import OUT, seal, verify_start, write
from .diagnose_archived import COMMANDS, SEEDS, choices, load_models, score_sensors, start_batch
from .protocol import verify_precommit


def footprint(path, hue, z):
    image = cv2.imread(str(path))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, hue[0], hue[1])
    camera = workspace_camera(image.shape[1], image.shape[0])
    ys, xs = np.nonzero(mask)
    rays = (np.column_stack((xs, ys, np.ones(len(xs)))) @ np.linalg.inv(camera.K).T) @ camera.R.T
    xy = (camera.eye + rays * ((z - camera.eye[2]) / rays[:, 2])[:, None])[:, :2]
    return xy[(xy[:, 0] > .34) & (xy[:, 0] < .57) & (xy[:, 1] > -.16) & (xy[:, 1] < -.05), 0]


def rgb_rules(folder):
    """Replicate the frozen B/C rigid and gap-aware RGB references."""
    hsv = cv2.cvtColor(cv2.imread(str(folder / "prepickup-nest-crop.png")), cv2.COLOR_BGR2HSV)
    _, xs = np.nonzero(cv2.inRange(hsv, (15, 120, 110), (45, 255, 255)))
    target = -12 if len(xs) and np.median(xs) > 192 else 12
    image = folder / "start-workspace.png"
    tab = footprint(image, ((12, 60, 85), (20, 255, 255)), .012)
    stop = footprint(image, ((40, 80, 40), (90, 255, 255)), .012)
    gap = float(1000 * (np.quantile(tab, .01) - np.quantile(stop, .99))) if len(stop) > 30 and len(tab) > 30 else None
    slip = 0 if gap is None else min(24, max(0, 27 - gap))
    return dict(rigid=target, gap_aware=min(COMMANDS, key=lambda command: abs(command - slip - target)), gap_rgb_mm=gap)


def main():
    if (OUT / "audit/attempts").exists():
        raise ValueError("Branch attempts existed before decision issuance")
    manifest = verify_precommit()
    starts = {j["scene_id"]: verify_start(j["scene_id"]) for j in manifest["scenes"]}
    write(OUT / "decisions-issued.json", {"issued": True, "scene_count": len(starts)})
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    models = {seed: load_models(seed) for seed in SEEDS}
    scenes = {}
    for job in manifest["scenes"]:
        ident = job["scene_id"]
        folder = starts[ident]
        batch = start_batch(folder, job["carry_goal_pose"])
        seeds = {}
        for seed, model in models.items():
            forecast, _ = score_sensors(model, batch)
            seeds[str(seed)] = {name: scores | {"choices": choices(scores)} for name, scores in forecast.items()}
        scenes[ident] = dict(seeds=seeds, references=rgb_rules(folder))
    write(OUT / "decisions.json", dict(commands_mm=COMMANDS, primary="weighted", scenes=scenes))
    paths = ["decisions.json", "decisions-issued.json", "precommit.sha256.json",
             *[f"starts/{ident}/receipt.json" for ident in scenes]]
    write(OUT / "decisions.sha256.json", seal(OUT, paths))
    print(f"Sealed pre-pickup decisions for {len(scenes)} scenes.", flush=True)


if __name__ == "__main__":
    main()
