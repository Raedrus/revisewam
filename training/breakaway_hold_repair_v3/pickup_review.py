"""Stage the blind terminal panels and score the single sealed branch grid."""
import argparse
from statistics import median

import numpy as np
import torch

from training.guide_reversal.review import pool_review, terminal_labels, terminal_paths

from training.breakaway_hold_repair.common import get_held_offset
from training.breakaway_hold_repair.diagnose import hand_view
from training.breakaway_hold_repair_v2.arrival_depth import estimate_depth
from training.world_model.dataset import WRIST_HAND_CROP_FRAC, _finger_features_seq

from .common import COMMANDS, OUT, SEEDS, digest, log, read, seal, verify, write
from .pickup_policy import DEST, METHODS, batch, checked_receipts, image, load_models, reserve, winner
from .protocol import THRESHOLDS
from .fit_downstream import CONTROL, MAIN

MODES = ("weighted", "seat")
POINTS = ("forecast", "observed_arrival")
CELLS = {f"{s}/{c}" for s in ("OI", "IO") for c in ("free", "far", "close")}
READABLE = ("seated", "missed")


def stage():
    checked_receipts()
    pool_review.stage(DEST)
    scoring = DEST / "scoring"
    panels = sorted(str(p.relative_to(scoring)) for p in (scoring / "blind-review").glob("panel-*.png"))
    write(scoring / "blind-review-input.json", seal(scoring, ["blind-review-key.json", *panels]))


def publish(manifest):
    scoring = DEST / "scoring"
    verify(scoring, read(scoring / "blind-review-input.json"))
    path = terminal_paths(DEST)
    rows = [line.split(maxsplit=2) for line in path.read_text().splitlines() if line.strip()]
    if len(rows) != 72 or any(len(row) != 3 or row[0] != str(i) or row[1] not in (*READABLE, "unknown")
                              for i, row in enumerate(rows, 1)):
        raise ValueError("Expected 72 ordered blind labels with visual reasons")
    reserve(DEST / "scoring-issued.json")
    pool_review.publish(DEST, path)
    jobs = [{"jobs": [{"trial_id": tid} for scene in manifest["scenes"] for tid in scene["branches"].values()]}]
    return terminal_labels(DEST, jobs)


def archived_branches(manifest, labels):
    measure = get_held_offset()
    scenes = {}
    for scene in manifest["scenes"]:
        branches = {}
        for cmd, tid in scene["branches"].items():
            flags = read(DEST / "audit/trials" / tid / "outcomes.json")
            row = dict(trial_id=tid, label=labels[tid], arrived=flags["arrived"], lifted=flags["lifted"])
            if cmd == "32" and scene["pickup_condition"] == "close" and row["arrived"]:
                trial = DEST / "trials" / tid
                rgb, _, visual = hand_view(trial / "arrival-wrist.png")
                with np.load(trial / "encoders.npz", allow_pickle=False) as enc:
                    q = enc["q_arrival_hist"][-1]
                try:
                    held = float(measure((None, rgb, q)))
                except ValueError:
                    held = None
                depth = estimate_depth(rgb, q)
                row["arrival_rgb_diagnostic"] = dict(held_offset_mm=held, **visual, **(depth or {}))
            branches[cmd] = row
        scenes[scene["scene_id"]] = dict(scene, outcomes=branches, seeds={})
    return scenes


@torch.no_grad()
def evaluate(scenes, decisions, device):
    for seed in SEEDS:
        _, models = load_models(seed, device)
        for ident, scene in scenes.items():
            root = DEST / "starts" / ident
            if digest(root / "receipt.json") != decisions[ident]["start_receipt_sha256"]:
                raise ValueError("Start receipt differs from sealed forecast")
            verify(root, read(root / "receipt.json"))
            nest = image(root / "prepickup-nest-crop.png", device)
            forecast = decisions[ident]["seeds"][str(seed)]
            scores = {arm: {point: {mode: {} for mode in MODES} for point in POINTS}
                      for arm in METHODS}
            for cmd, row in scene["outcomes"].items():
                sealed = forecast["branches"][cmd]
                for arm in METHODS:
                    for mode in MODES:
                        scores[arm]["forecast"][mode][cmd] = sealed[mode][arm]
                if row["arrived"]:
                    trial = DEST / "trials" / row["trial_id"]
                    wrist = image(trial / "arrival-wrist.png", device, WRIST_HAND_CROP_FRAC)
                    with np.load(trial / "encoders.npz", allow_pickle=False) as enc:
                        fingers = batch(_finger_features_seq(enc["q_arrival_hist"]), device)
                    for arm, (head, reader, _) in models.items():
                        p = float(head(reader(wrist, fingers), nest).sigmoid())
                        scores[arm]["observed_arrival"]["seat"][cmd] = p
                        scores[arm]["observed_arrival"]["weighted"][cmd] = p * sealed["lift"] * sealed["arrival"]
            rankings = {arm: {point: {mode: winner(probs) if len(probs) == len(COMMANDS) else None
                                     for mode, probs in variants.items()}
                              for point, variants in values.items()}
                        for arm, values in scores.items()}
            for arm in METHODS:
                for mode in MODES:
                    if rankings[arm]["forecast"][mode] != forecast["choices"][mode][arm]:
                        raise ValueError("Forecast choice differs from the seal")
            scene["seeds"][str(seed)] = dict(scores=scores, choices=rankings)


def cell(scene):
    return f'{scene["setting"]}/{scene["pickup_condition"]}'


def label_for(scene, command):
    return scene["outcomes"][command]["label"] if command is not None else "unavailable"


def metrics(rows, mode):
    labels = [label_for(scene, cmd) for scene, cmd, _ in rows]
    margins, errors = [], []
    for scene, cmd, probs in rows:
        outcomes = {c: row["label"] for c, row in scene["outcomes"].items()}
        missed = [probs[c] for c, label in outcomes.items() if label == "missed" and c in probs]
        if cmd is not None and missed:
            margins.append(probs[cmd] - max(missed))
        for c, p in probs.items():
            label = outcomes[c]
            if label in READABLE:
                target = label == "seated"
                errors.append((p - target) ** 2)
    return dict(seats=labels.count("seated"), scenes=len(labels), available=len(labels)-labels.count("unavailable"),
                unknown=labels.count("unknown"), median_margin=median(margins) if margins else None,
                margin_n=len(margins), brier=sum(errors)/len(errors) if errors else None, brier_n=len(errors))


def summarize(rows, mode):
    return dict(overall=metrics(rows, mode),
                cells={key: metrics([row for row in rows if cell(row[0]) == key], mode)
                       for key in sorted(CELLS)},
                io_free_far=metrics([row for row in rows if cell(row[0]) in {"IO/free", "IO/far"}], mode))


def compare(scenes, preferred, reference):
    a, b = ([label_for(scene, cmd) for scene, cmd in zip(scenes, choices, strict=True)]
            for choices in (preferred, reference))
    pairs = list(zip(a, b, strict=True))
    return dict(gains=sum(x == "seated" and y == "missed" for x, y in pairs),
                losses=sum(x == "missed" and y == "seated" for x, y in pairs),
                ties=sum(x == y and x in READABLE for x, y in pairs),
                unresolved=sum(x not in READABLE or y not in READABLE for x, y in pairs))


def summarize_seeds(scenes, constants):
    results = {}
    for seed in map(str, SEEDS):
        methods = {arm: {point: {mode: summarize([
            (scene, scene["seeds"][seed]["choices"][arm][point][mode],
             scene["seeds"][seed]["scores"][arm][point][mode]) for scene in scenes], mode)
            for mode in MODES} for point in POINTS} for arm in METHODS}
        primary = lambda arm: methods[arm]["forecast"]["weighted"]
        rvq = primary(MAIN)
        count = rvq["overall"]["seats"]
        close = rvq["cells"]["OI/close"]["median_margin"]
        io = rvq["io_free_far"]["median_margin"]
        checks = dict(total=count >= THRESHOLDS["first_pass_seats"],
                      beats_fixed_plus_12=count > constants["12"]["overall"]["seats"],
                      beats_prev_vq=count > primary("prev-vq")["overall"]["seats"],
                      all_cells=all(row["seats"] >= THRESHOLDS["cell_seats"] for row in rvq["cells"].values()),
                      oi_close_margin=close is not None and close >= THRESHOLDS["median_margin"],
                      io_free_far_margin=io is not None and io >= THRESHOLDS["median_margin"])
        choice = lambda arm: [s["seeds"][seed]["choices"][arm]["forecast"]["weighted"] for s in scenes]
        paired = {arm: compare(scenes, choice(MAIN), choice(arm)) for arm in ("rvq-v2", CONTROL, "prev-vq")}
        paired["fixed_plus_12"] = compare(scenes, choice(MAIN), ["12"] * len(scenes))
        results[seed] = dict(methods=methods, primary_checks=checks, passed=all(checks.values()), paired=paired)
    return results


def score(device):
    manifest = checked_receipts()
    labels = publish(manifest)
    scenes = archived_branches(manifest, labels)
    evaluate(scenes, read(DEST / "decisions.json"), device)
    rows = list(scenes.values())
    constants = {str(c): summarize([(s, str(c), {str(v): float(c == v) for v in COMMANDS}) for s in rows],
                                   "weighted") for c in COMMANDS}
    oracle = sum(any(row["label"] == "seated" for row in s["outcomes"].values()) for s in rows)
    seeds = summarize_seeds(rows, constants)
    passing = [seed for seed in SEEDS if seeds[str(seed)]["passed"]]
    write(OUT / "results/prepickup.json", dict(
        passed=len(passing) >= THRESHOLDS["passing_seeds"], passing_seeds=passing,
        primary={"point": "forecast", "mode": "weighted", "io_free_far_margin": "pooled_across_free_and_far"},
        readable_branches=sum(label in READABLE for label in labels.values()), best_executed=oracle,
        decisions_sha256=digest(DEST / "decisions.sha256.json"),
        review_receipt_sha256=digest(DEST / "scoring/review-receipt.json"),
        constants=constants, seeds=seeds, scenes=scenes,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage", "score"))
    args = parser.parse_args()
    assert hasattr(pool_review, "stage")
    log("pickup_review")
    torch.set_num_threads(1)
    if args.phase == "stage":
        stage()
    else:
        score(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
