"""Frozen-reader warm start, development selection, and one locked evaluation."""
import argparse
import copy
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from training.world_model.dataset import PoolBDataset
from training.world_model.train import _augment_tensor_batch, full_pool_split, set_seed

from .model_eval import Samples, SeatingHead, branch_scores, metrics, original_bundle, score, study_data
from .protocol import (ORIGINAL, OUT, PYTHON, digest, frozen_inputs, read,
                       record_command, seal, verify, write)

SEEDS = (0, 1, 2)
STEPS = tuple(range(0, 301, 50))
ARMS = ("vq", "nest-only", "original-only")
CODE = Path(__file__).resolve().parent


class SpatialHead(nn.Module):
    def __init__(self, bundle):
        super().__init__()
        self.cnn = copy.deepcopy(bundle["fixture_enc"].stem.conv)
        self.pool = nn.AdaptiveMaxPool2d((4, 4))
        self.projection = nn.Linear(128, 32)
        self.cell = nn.Sequential(nn.Linear(38, 32), nn.SiLU(), nn.Linear(32, 16))
        self.readout = nn.Sequential(nn.Linear(256, 64), nn.SiLU(), nn.Linear(64, 1))
        axis = torch.linspace(-1, 1, 4)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("coords", torch.stack((x.flatten(), y.flatten()), dim=-1))

    def forward(self, grip, nest):
        features = self.pool(self.cnn((nest - .5) * 2)).flatten(2).transpose(1, 2)
        features = self.projection(features)
        coords = self.coords.expand(len(nest), -1, -1)
        grip = grip[:, None, :].expand(-1, 16, -1)
        return self.readout(self.cell(torch.cat((features, coords, grip), dim=-1)).flatten(1)).flatten()


def head_for(arm, bundle):
    return SpatialHead(bundle) if arm == "spatial" else SeatingHead(bundle, nest_only=arm == "nest-only")


def baseline_confirmation(device):
    study, samples = study_data("confirmation")
    result = {}
    for seed in SEEDS:
        bundle, checksum = original_bundle(seed, device)
        result[str(seed)] = dict(original_bundle_sha256=checksum, **score(
            SeatingHead(bundle), study, samples, samples.grip_codes(bundle["reader"], device)))
    write(OUT / "results/confirmation-baseline.json", dict(
        confirmation_sha256=digest(OUT / "results/confirmation.json"), seeds=result))


def old_data():
    original = PoolBDataset(ORIGINAL, include_unknown=True)
    _, _, receipt = full_pool_split(original, "matched_hold_group", .2)
    data = {part: Samples(ORIGINAL, receipt["trial_ids"][part]) for part in ("train", "development")}
    return data, receipt


def configure(seed, device, arm):
    bundle, checksum = original_bundle(seed, device)
    set_seed(seed)
    head = head_for(arm, bundle).to(device).requires_grad_(True)
    return bundle, checksum, head


def batch_inputs(samples, codes, ids):
    return samples.nest[ids].to(codes.device), codes[ids], [samples.labels[idx] for idx in ids]


def fit_arm(arm, seed, device, old, new, study):
    bundle, checksum, head = configure(seed, device, arm)
    old_train, old_dev = old["train"], old["development"]
    new_train, new_dev = new["train"], new["development"]
    reader = bundle["reader"]
    old_codes, new_codes, old_dev_codes, new_dev_codes = (
        dataset.grip_codes(reader, device) for dataset in (old_train, new_train, old_dev, new_dev))
    optimizer = torch.optim.AdamW(head.parameters(), lr=.0003, weight_decay=.0001)
    readable_old, readable_new = ([i for i, label in enumerate(s.labels) if label is not None]
                                   for s in (old_train, new_train))
    orig_rng = np.random.default_rng([seed, 0])
    new_rng = np.random.default_rng([seed, 1])
    extra_orig_rng = np.random.default_rng([seed, 2])
    orig_draws = orig_rng.choice(readable_old, size=(300, 8), replace=True)
    new_draws = (extra_orig_rng.choice(readable_old, size=(300, 8), replace=True)
                 if arm == "original-only" else new_rng.choice(readable_new, size=(300, 8), replace=True))
    log = []
    best = None
    selected_weights = None
    for step in range(301):
        if step in STEPS:
            earlier = metrics(old_dev.labels, branch_scores(head, old_dev, old_dev_codes))
            current = score(head, study, new_dev, new_dev_codes)
            if earlier["brier"] is None or current["branch_metrics"]["brier"] is None:
                raise ValueError("Unaugmented Brier validation requires readable labels in both sets")
            brier = .5 * (earlier["brier"] + current["branch_metrics"]["brier"])
            key = (-current["joint_reversals"], brier, step)
            log.append(dict(step=step, old_development=earlier, new_development=current, mean_brier=brier))
            if best is None or key < best:
                best = key
                selected_weights = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        if step == 300:
            break
        head.train()
        source, grip_codes = (old_train, old_codes) if arm == "original-only" else (new_train, new_codes)
        nx, cx, yx = batch_inputs(old_train, old_codes, orig_draws[step])
        ny, cy, yy = batch_inputs(source, grip_codes, new_draws[step])
        nest = _augment_tensor_batch(torch.cat((nx, ny)), strong=True)
        grip = torch.cat((cx, cy))
        labels = torch.tensor(yx + yy, device=device, dtype=torch.float32)
        loss = nn.functional.binary_cross_entropy_with_logits(head(grip, nest), labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    folder = OUT / "models" / arm
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"seed-{seed}.pt"
    with path.open("xb") as stream:
        torch.save(dict(original_bundle_sha256=checksum, arm=arm, seed=seed, state=selected_weights), stream)
    receipt = dict(seed=seed, arm=arm, parameters=sum(p.numel() for p in head.parameters()),
                   selected_step=best[2], checkpoint_sha256=digest(path), original_bundle_sha256=checksum,
                   draws=dict(original=[[old_train.ids[i] for i in batch] for batch in orig_draws],
                              second=[[source.ids[i] for i in batch] for batch in new_draws]),
                   unknown_skipped={"original_train": len(old_train.ids) - len(readable_old),
                                    "new_train": len(new_train.ids) - len(readable_new)},
                   validation=log)
    write(folder / f"seed-{seed}.json", receipt)
    return receipt


def dev_summary(passes):
    return {arm: {str(row["seed"]): next(report for report in row["validation"]
                                       if report["step"] == row["selected_step"])
                  for row in values} for arm, values in passes.items()}


def seed_passes(rows):
    return sum(row["new_development"]["joint_reversals"] >= 3 for row in rows.values())


def select(device):
    frozen_inputs()
    baseline = read(OUT / "results/confirmation-baseline.json")
    verify(OUT, {"results/confirmation.json": baseline["confirmation_sha256"]})
    if not read(OUT / "results/confirmation.json")["passed"]:
        raise ValueError("Training requires independent physical confirmation")
    dev = read(OUT / "results/development.json")
    if not dev["passed"]:
        write(OUT / "results/development-gate.json", dict(passed=False, reason="insufficient physical support",
                                                          physical_reversals=dev["strict_reversal_comparisons"]))
        return
    study, new_dev = study_data("development")
    _, new_train = study_data("train")
    new = dict(train=new_train, development=new_dev)
    old, receipt = old_data()
    code_hashes = {str(path.relative_to(OUT.parent.parent)): digest(path)
                   for path in sorted(CODE.glob("*.py"))}
    training_receipt = dict(original=receipt, new={p: d.ids for p, d in new.items()},
                            source_sha256=code_hashes,
                            optimizer=dict(name="AdamW", lr=.0003, weight_decay=.0001,
                                           batch_size=16, updates=300, eval_steps=STEPS),
                            training_publications=seal(OUT, ["results/train.json", "results/development.json"]))
    write(OUT / "models/fit-inputs.json", training_receipt)
    original = {}
    for seed in SEEDS:
        bundle, checksum = original_bundle(seed, device)
        head = SeatingHead(bundle)
        reader = bundle["reader"]
        original[str(seed)] = dict(original_bundle_sha256=checksum,
                                   old_development=metrics(old["development"].labels, branch_scores(
                                       head, old["development"], old["development"].grip_codes(reader, device))),
                                   new_development=score(head, study, new_dev, new_dev.grip_codes(reader, device)))
    passes = {arm: [fit_arm(arm, seed, device, old, new, study) for seed in SEEDS] for arm in ARMS}
    summary = dev_summary(passes)
    architecture = "vq" if seed_passes(summary["vq"]) >= 2 else None
    if architecture is None:
        passes["spatial"] = [fit_arm("spatial", seed, device, old, new, study) for seed in SEEDS]
        summary = dev_summary(passes)
        if seed_passes(summary["spatial"]) >= 2:
            architecture = "spatial"
    write(OUT / "results/development-gate.json", dict(
        passed=bool(architecture), selected=architecture, physical_reversals=dev["strict_reversal_comparisons"],
        reason=None if architecture else "both seating heads failed development model threshold",
        original_passed=seed_passes(original) >= 2, original=original, warm_starts=summary))
    if architecture:
        names = [f"models/{arm}/seed-{seed}.pt" for arm in passes for seed in SEEDS]
        write(OUT / "models/selection.json", dict(architecture=architecture, seeds=SEEDS,
                                                  weights_sha256=seal(OUT, names),
                                                  development_receipt_sha256=digest(
                                                      OUT / "results/development-gate.json")))


def locked(device):
    selection = read(OUT / "models/selection.json")
    verify(OUT, selection["weights_sha256"] | {
        "results/development-gate.json": selection["development_receipt_sha256"]})
    study, samples = study_data("locked")
    result = {}
    for seed in SEEDS:
        bundle, checksum = original_bundle(seed, device)
        codes = samples.grip_codes(bundle["reader"], device)
        result.setdefault("original", {})[str(seed)] = score(SeatingHead(bundle), study, samples, codes)
        for arm in ("vq", "nest-only", "original-only", "spatial"):
            name = f"models/{arm}/seed-{seed}.pt"
            if name not in selection["weights_sha256"]:
                continue
            state = torch.load(OUT / name, map_location=device, weights_only=True)
            if (state["seed"], state["arm"], state["original_bundle_sha256"]) != (seed, arm, checksum):
                raise ValueError(f"Seed-matched weight provenance failed for {name}")
            head = head_for(arm, bundle).to(device)
            head.load_state_dict(state["state"])
            result.setdefault(arm, {})[str(seed)] = score(head, study, samples, codes)
    architecture = selection["architecture"]
    physical = study["strict_reversal_comparisons"]
    write(OUT / "results/locked-scores.json", dict(
        selected=architecture, physical_reversals=physical, scheduled_resets=study["scheduled_resets"],
        passed=physical >= 3 and sum(row["joint_reversals"] >= 3 for row in result[architecture].values()) >= 2,
        arms=result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("confirmation-baseline", "fit", "locked"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if args.action == "confirmation-baseline":
        baseline_confirmation(device)
    elif args.action == "fit":
        select(device)
    else:
        if (OUT / "results/locked-scores.json").exists():
            raise FileExistsError("The locked A check was already scored")
        locked(device)


if __name__ == "__main__":
    record_command(OUT, [PYTHON, "-m", "training.guide_reversal.fit", *sys.argv[1:]])
    main()
