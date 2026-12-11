"""Precommit, seal and score the conditional end-to-end Fixture A test."""
import argparse
import itertools
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import torch

from training.world_model.dataset import (
    GRASP_SCALE_MM, PICKUP_WS_CROP_FRAC, WRIST_HAND_CROP_FRAC, WRIST_START_CROP_FRAC,
    _finger_features_seq, _load_rgb,
)

from .fit import SEEDS, head_for
from .model_eval import SeatingHead, original_bundle
from .protocol import (BOUNDS, GOAL, OUT, PYTHON, ROOT, digest, geometry, oid, read,
                       record_command, seal, verify, write)
from .review import pool_review, terminal_paths

EVAL = OUT / "prepickup"
COMMANDS = (-12, 12, 32)
STOPS_MM = {"free": None, "close": .8, "far": 40.}
SEED = 421706


def precommit():
    locked = read(OUT / "results/locked-scores.json")
    if not locked["passed"]:
        raise ValueError("Pre-pickup evaluation requires a passed locked A check")
    model = read(OUT / "models/selection.json")
    selection = read(OUT / "results/qualification.json")["selection"]
    if locked["selected"] != model["architecture"]:
        raise ValueError("Locked model differs from sealed selection")
    verify(OUT, model["weights_sha256"])
    rng = random.Random(SEED)
    scenes = []
    design = geometry(27, 32)
    for reset in range(2):
        jitter = [round(rng.uniform(-bound, bound), 3) for bound in BOUNDS]
        for setting, (condition, gap) in itertools.product(selection["comparison"], STOPS_MM.items()):
            ident = oid("prepickup", SEED, reset, condition, setting)
            order = list(COMMANDS)
            rng.shuffle(order)
            scenes.append(dict(scene_id=ident, reset=reset, setting=setting, pickup_condition=condition,
                               stop_gap_mm=gap, reset_jitter=jitter, lip_x_mm=selection["lip_x_mm"],
                               guide_magnitudes_mm=design[setting], order=order,
                               branches={str(offset): oid(ident, offset) for offset in COMMANDS}))
    rng.shuffle(scenes)
    if len({j["scene_id"] for j in scenes}) != 12 or len({tid for j in scenes for tid in j["branches"].values()}) != 36:
        raise ValueError("Expected 12 unique scenes and 36 unique branches")
    for name in ("logs", "starts", "audit", "scoring"):
        (EVAL / name).mkdir(parents=True, exist_ok=False)
    qualification = read(OUT / "qualification/manifest.json")
    candidate = model["architecture"]
    folder = Path(__file__).resolve().parent
    code = ["prepickup.py", "prepickup_scene.py"]
    new_sources = {str(path.relative_to(ROOT)): digest(path) for path in (folder / name for name in code)}
    write(EVAL / "manifest.json", dict(
        scenes=scenes, count=36, randomization_seed=SEED, capture=qualification["capture"],
        breakaway=qualification["breakaway"], selection=selection, architecture=candidate,
        source_sha256=qualification["source_sha256"] | new_sources,
        passed_locked_sha256=digest(OUT / "results/locked-scores.json"),
        weights_sha256={key: value for key, value in model["weights_sha256"].items()
                        if key.startswith(f"models/{candidate}/")},
    ))
    write(EVAL / "manifest.sha256.json", seal(EVAL, ["manifest.json"]))


def frozen_plan():
    verify(EVAL, read(EVAL / "manifest.sha256.json"))
    manifest = read(EVAL / "manifest.json")
    verify(ROOT, manifest["source_sha256"])
    verify(OUT, manifest["weights_sha256"] | {"results/locked-scores.json": manifest["passed_locked_sha256"]})
    return manifest


def launch(phase):
    manifest = frozen_plan()
    environment = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1")
    for index, scene in enumerate(manifest["scenes"]):
        argv = [PYTHON, "-u", "-m", "training.guide_reversal.prepickup_scene", str(index), phase]
        record_command(OUT, ["env", f"PYTHONPATH={ROOT}", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1",
                             "PYTHONDONTWRITEBYTECODE=1", *argv])
        with (EVAL / "logs" / f"{scene['scene_id']}-{phase}.log").open("a") as log:
            subprocess.run(argv, env=environment, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def load_heads(seed, manifest, device):
    original, checksum = original_bundle(seed, device)
    candidate, _ = original_bundle(seed, device)
    arm = manifest["architecture"]
    state = torch.load(OUT / "models" / arm / f"seed-{seed}.pt", map_location=device, weights_only=True)
    if (state["arm"], state["seed"], state["original_bundle_sha256"]) != (arm, seed, checksum):
        raise ValueError("Pre-pickup checkpoint is not paired to its original R/G")
    head = head_for(arm, candidate).to(device)
    head.load_state_dict(state["state"])
    return original, SeatingHead(original).eval(), head.eval()


def batch(value, device):
    return torch.as_tensor(value, device=device, dtype=torch.float32).unsqueeze(0)


def load_start(scene, device):
    path = EVAL / "starts" / scene
    verify(path, read(path / "receipt.json"))
    with np.load(path / "encoders.npz", allow_pickle=False) as enc:
        q = batch(enc["q_start"], device)
        tip = batch(enc["tip_start"], device)
    workspace = batch(_load_rgb(path / "start-workspace.png", PICKUP_WS_CROP_FRAC), device)
    wrist = batch(_load_rgb(path / "start-wrist.png", WRIST_START_CROP_FRAC), device)
    nest = batch(_load_rgb(path / "prepickup-nest-crop.png"), device)
    return workspace, wrist, q, tip, nest


@torch.no_grad()
def decide(device):
    manifest = frozen_plan()
    if (EVAL / "audit/attempts").exists():
        raise RuntimeError("Pre-pickup choices must be sealed before any executed branch")
    decisions = {}
    for seed in SEEDS:
        bundle, original, candidate = load_heads(seed, manifest, device)
        base, adapter = bundle["base_model"], bundle["adapter"]
        records = {}
        for scene in manifest["scenes"]:
            ident = scene["scene_id"]
            ws, wrist, q, tip, nest = load_start(ident, device)
            z0 = base.encode_start(ws, wrist, q, tip)
            goal = batch(GOAL, device)
            scores = {}
            for offset in COMMANDS:
                command = batch([offset / GRASP_SCALE_MM], device)
                result = base.rollout(z0, command, goal)
                grip = adapter.rollout(ws, wrist, q, z0, result["z_lift"], command, goal)["c_arr_hat"]
                lift, arrive = (float(result[key].sigmoid().item()) for key in ("logit_lift", "logit_arr"))
                seat = {key: float(head(grip, nest).sigmoid().item())
                        for key, head in (("original", original), ("candidate", candidate))}
                scores[str(offset)] = dict(lift=lift, arrival=arrive, seat=seat,
                                          joint={key: lift * arrive * value for key, value in seat.items()})
            chosen = {key: max(COMMANDS, key=lambda v: scores[str(v)]["joint"][key])
                      for key in ("original", "candidate")}
            records[ident] = dict(scores=scores, chosen=chosen)
        decisions[str(seed)] = records
    write(EVAL / "decisions.json", decisions)
    anchors = ["manifest.sha256.json", "decisions.json"] + [
        f"starts/{scene['scene_id']}/receipt.json" for scene in manifest["scenes"]
    ]
    write(EVAL / "decisions.sha256.json", seal(EVAL, anchors))


def branch_receipts(manifest):
    for scene in manifest["scenes"]:
        for tid in scene["branches"].values():
            verify(EVAL, read(EVAL / "audit/attempts" / tid / "receipt.json"))


def stage_terminal():
    manifest = frozen_plan()
    verify(EVAL, read(EVAL / "decisions.sha256.json"))
    branch_receipts(manifest)
    pool_review.stage(EVAL)
    files = sorted(str(path.relative_to(EVAL)) for path in (EVAL / "scoring/blind-review").glob("panel-*.png"))
    write(EVAL / "terminal-input.sha256.json", seal(EVAL, files + ["scoring/blind-review-key.json"]))


@torch.no_grad()
def score(device):
    manifest = frozen_plan()
    verify(EVAL, read(EVAL / "decisions.sha256.json") | read(EVAL / "terminal-input.sha256.json"))
    branch_receipts(manifest)
    if not (EVAL / "scoring/review-receipt.json").exists():
        pool_review.publish(EVAL, terminal_paths(EVAL))
    receipt = read(EVAL / "scoring/review-receipt.json")
    verify(EVAL, {"scoring/blind-review/labels.txt": receipt["review_sha256"]})
    labels = dict(zip(read(EVAL / "scoring/blind-review-key.json"),
                      (line.split(maxsplit=2)[1] for line in terminal_paths(EVAL).read_text().splitlines() if line),
                      strict=True))
    actual = {}
    for scene in manifest["scenes"]:
        branches = {}
        for offset, tid in scene["branches"].items():
            if read(EVAL / "trials" / tid / "labels.json") != {"visual_seat": labels[tid]}:
                raise ValueError(f"Published terminal label differs from review for {tid}")
            outcomes = read(EVAL / "audit/trials" / tid / "outcomes.json")
            branches[offset] = dict(trial_id=tid, label=labels[tid], **outcomes)
        actual[scene["scene_id"]] = dict(scene, outcomes=branches)
    decisions = read(EVAL / "decisions.json")
    results = {}
    for seed in SEEDS:
        bundle, _, candidate = load_heads(seed, manifest, device)
        rows = []
        for ident, scene in actual.items():
            choice = decisions[str(seed)][ident]["chosen"]
            outcomes = scene["outcomes"]
            scored = {key: outcomes[str(offset)]["label"] for key, offset in choice.items()}
            diagnostic = {}
            diagnostic_winners = {}
            grip_forecast_loses_order = False
            if scored["candidate"] != "seated":
                _, _, _, _, nest = load_start(ident, device)
                for offset, outcome in outcomes.items():
                    trial = EVAL / "trials" / outcome["trial_id"]
                    probs = dict(prepickup=decisions[str(seed)][ident]["scores"][offset]["seat"]["candidate"])
                    with np.load(trial / "encoders.npz", allow_pickle=False) as enc:
                        if outcome["arrived"]:
                            fingers = batch(_finger_features_seq(enc["q_arrival_hist"]), device)
                            wrist = batch(_load_rgb(trial / "arrival-wrist.png", WRIST_HAND_CROP_FRAC), device)
                            grip = bundle["reader"](wrist, fingers)
                            probs["observed_arrival"] = float(candidate(grip, nest).sigmoid().item())
                        if outcome["lifted"]:
                            q_lift = batch(enc["q_lift"], device)
                            tip_lift = batch(enc["tip_lift"], device)
                            fingers = batch(_finger_features_seq(enc["q_lift"])[0], device)
                            wrist = batch(_load_rgb(trial / "lift-wrist.png", WRIST_HAND_CROP_FRAC), device)
                            z_lift = bundle["base_model"].encode_lift(wrist, q_lift, tip_lift)
                            c_lift = bundle["reader"](wrist, fingers)
                            predicted = bundle["adapter"].carry_from_lift_code(c_lift, z_lift, batch(GOAL, device))
                            probs["observed_lift_imagined_carry"] = float(candidate(predicted, nest).sigmoid().item())
                    diagnostic[offset] = probs
                for point in ("observed_arrival", "observed_lift_imagined_carry", "prepickup"):
                    if all(point in values for values in diagnostic.values()):
                        ordered = sorted(diagnostic, key=lambda offset: diagnostic[offset][point], reverse=True)
                        if diagnostic[ordered[0]][point] - diagnostic[ordered[1]][point] > 1e-7:
                            diagnostic_winners[point] = ordered[0]
                observed = diagnostic_winners.get("observed_arrival")
                forecast = diagnostic_winners.get("prepickup")
                grip_forecast_loses_order = bool(observed and forecast and outcomes[observed]["label"] == "seated"
                                                 and outcomes[forecast]["label"] == "missed")
            rows.append(dict(scene_id=ident, chosen=choice, selected_outcomes=scored, diagnostic=diagnostic,
                             seating_only_winners=diagnostic_winners,
                             grip_forecast_loses_order=grip_forecast_loses_order))
        results[str(seed)] = dict(rows=rows, first_pass={
            key: sum(row["selected_outcomes"][key] == "seated" for row in rows)
            for key in ("original", "candidate")})
    constants = {str(offset): sum(scene["outcomes"][str(offset)]["label"] == "seated" for scene in actual.values())
                 for offset in COMMANDS}
    write(OUT / "results/prepickup.json", dict(
        scenes=len(actual), branches=len(labels), unknown=list(labels.values()).count("unknown"), seeds=results,
        best_constant=max(constants.values()), constants=constants,
        best_executed=sum(any(row["label"] == "seated" for row in scene["outcomes"].values())
                          for scene in actual.values()), executed=actual))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("precommit", "capture", "decide", "execute", "terminal", "score"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "precommit":
        precommit()
    elif args.action in ("capture", "execute"):
        launch(args.action)
    elif args.action == "decide":
        decide(torch.device(args.device))
    elif args.action == "terminal":
        stage_terminal()
    else:
        score(torch.device(args.device))


if __name__ == "__main__":
    record_command(OUT, [PYTHON, "-m", "training.guide_reversal.prepickup", *sys.argv[1:]])
    main()
