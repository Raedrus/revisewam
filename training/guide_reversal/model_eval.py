"""Observed-hold branch scores and matched wrist-by-nest reversal tables."""
from collections import Counter
from pathlib import Path

import torch
from torch import nn

from training.world_model.eval_transfer import load_bundle
from training.world_model.metrics import auroc, balanced_accuracy, brier_score

from .observations import load_observation, seat_label
from .protocol import HOLDS, MODEL, OUT, digest, read, stage_root
from .ranking import EPS, reversal_score


class SeatingHead(nn.Module):
    def __init__(self, bundle, *, nest_only=False):
        super().__init__()
        self.fixture = bundle["fixture_enc"]
        self.scorer = bundle["scorer"]
        self.nest_only = nest_only

    def forward(self, grip, nest):
        if self.nest_only:
            grip = torch.zeros_like(grip)
        return self.scorer(grip, self.fixture(nest)).flatten()


def original_bundle(seed, device):
    expected = {row["seed"]: row["sha256"] for row in read(MODEL / "checkpoint_verification.json")}
    path = MODEL / f"seed_{seed}/bundle.pt"
    if digest(path) != expected[seed]:
        raise ValueError(f"Original bundle {seed} does not match its published hash")
    bundle = load_bundle(path, device)
    if bundle["seed"] != seed or bundle["config"]["c_dim"] != 4 or bundle["config"]["use_base_z"]:
        raise ValueError(f"Unexpected frozen model configuration for seed {seed}")
    return bundle, expected[seed]


class Samples:
    """Image and encoder cache keyed by opaque IDs that are never model inputs."""
    def __init__(self, folder: Path, ids):
        self.ids = list(ids)
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate trial ID in an observation split")
        self.index = {tid: i for i, tid in enumerate(self.ids)}
        observations = [load_observation(folder / "trials" / tid) for tid in self.ids]
        self.labels = [seat_label(folder / "trials" / tid) for tid in self.ids]
        self.nest = torch.stack([obs.nest for obs in observations])
        self.wrist = torch.stack([obs.wrist for obs in observations])
        self.fingers = torch.stack([obs.fingers for obs in observations])

    @torch.no_grad()
    def grip_codes(self, reader, device):
        reader.eval()
        return torch.cat([reader(wrist.to(device), fingers.to(device))
                          for wrist, fingers in zip(self.wrist.split(32), self.fingers.split(32), strict=True)])


def metrics(labels, probabilities):
    known = [(label, probability) for label, probability in zip(labels, probabilities, strict=True)
             if label is not None and probability is not None]
    y = [label for label, _ in known]
    p = [prob for _, prob in known]
    return dict(scheduled=len(labels), scored_readable=len(y), unknown=sum(label is None for label in labels),
                seated=y.count(1), missed=y.count(0),
                auroc=auroc(y, p) if len(set(y)) == 2 else None,
                balanced_accuracy=balanced_accuracy(y, p) if y else None,
                brier=brier_score(y, p) if y else None)


@torch.no_grad()
def branch_scores(head, samples, codes):
    head.eval()
    return torch.cat([head(grip, nest.to(codes.device)).sigmoid().cpu()
                      for grip, nest in zip(codes.split(32), samples.nest.split(32), strict=True)]).tolist()


def study_data(stage):
    report = read(OUT / "results" / f"{stage}.json")
    ids = [row["trial_id"] for row in report["trials"]]
    return report, Samples(stage_root(stage), ids)


@torch.no_grad()
def score(head, study, samples, codes):
    head.eval()
    probabilities = branch_scores(head, samples, codes)
    comparison_rows = []
    orderings = []
    trial_rows = []
    blocks = {}
    for row, prob in zip(study["trials"], probabilities, strict=True):
        if row["trial_id"] != samples.ids[len(trial_rows)]:
            raise ValueError("Observation order differs from published rows")
        trial_rows.append(dict(trial_id=row["trial_id"], label=row["label"], setting=row["setting"],
                               hold_recipe_mm=row["grasp_offset_mm"], arrived=row["arrived"],
                               seat_probability=prob if row["arrived"] else None))
        group = (row["session_id"], row["lip_x_mm"], tuple(row["magnitude_set_mm"]))
        settings = blocks.setdefault(group, {})
        settings.setdefault(row["setting"], {})[row["grasp_offset_mm"]] = row
    for block, settings in blocks.items():
        for setting, rows in settings.items():
            branch = [rows[hold] for hold in HOLDS]
            if all(row["arrived"] for row in branch):
                a, b = [probabilities[samples.index[row["trial_id"]]] for row in branch]
                delta = a - b
                ordering = "negative" if delta > EPS else "positive" if delta < -EPS else "tie"
            else:
                delta, ordering = None, None
            orderings.append(dict(session_id=block[0], lip_x_mm=block[1], magnitude_set_mm=list(block[2]),
                                  setting=setting, negative_minus_positive=delta, winner=ordering))
    x, y = (study["selection"][key] for key in ("negative_wins", "positive_wins"))
    for physical in study["comparison_results"]:
        block = physical["session_id"], physical["lip_x_mm"], tuple(physical["magnitude_set_mm"])
        settings = blocks[block]
        margins, raw = [], {}
        for source in (x, y):
            wrists = [settings[source][hold] for hold in HOLDS]
            if not all(row["arrived"] for row in wrists):
                continue
            source_grips = codes[[samples.index[row["trial_id"]] for row in wrists]]
            means = {}
            for nest_setting in (x, y):
                ids = [samples.index[settings[nest_setting][hold]["trial_id"]] for hold in HOLDS]
                crops = samples.nest[ids].to(codes.device).repeat(2, 1, 1, 1)
                grip = source_grips.repeat_interleave(len(ids), dim=0)
                means[nest_setting] = head(grip, crops).sigmoid().reshape(2, len(ids)).mean(dim=1).tolist()
            row_margins = [means[x][0] - means[x][1], means[y][1] - means[y][0]]
            margins.append(row_margins)
            raw[source] = dict(margin_X=row_margins[0], margin_Y=row_margins[1], probabilities=means)
        model = bool(len(margins) == 2 and reversal_score(margins))
        eligible = physical["direction"] == [x, y]
        comparison_rows.append(dict(physical, scoring=raw, prescribed_physical_reversal=eligible,
                                    model_reversal=model, joint_reversal=model and eligible))
    physical_count = sum(row["prescribed_physical_reversal"] for row in comparison_rows)
    joint = sum(row["joint_reversal"] for row in comparison_rows)
    scored = [row["seat_probability"] for row in trial_rows]
    return dict(scheduled_blocks=study["scheduled_resets"], model_reversals=sum(
                    row["model_reversal"] for row in comparison_rows),
                physical_reversals=physical_count, joint_reversals=joint,
                conditional_accuracy=joint / physical_count if physical_count else None,
                branch_metrics=metrics(samples.labels, scored),
                class_counts=dict(Counter(row["label"] for row in trial_rows)),
                settings_metrics={setting: metrics(
                    [label for row, label in zip(trial_rows, samples.labels, strict=True) if row["setting"] == setting],
                    [row["seat_probability"] for row in trial_rows if row["setting"] == setting])
                    for setting in sorted({row["setting"] for row in trial_rows})},
                blocks=comparison_rows, setting_orderings=orderings, trials=trial_rows)
