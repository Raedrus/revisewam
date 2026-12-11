"""Fit the depth-augmented prepared-hold arms and evaluate both development sets."""
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from training.breakaway_hold_repair_v2.fit_downstream import evaluate as evaluate_nominal
from training.breakaway_hold_repair_v2.fit_downstream import pieces, tensors, vicreg
from training.guide_reversal.model_eval import Samples, SeatingHead, branch_scores, metrics, original_bundle
from training.guide_reversal.review import completed, terminal_labels
from training.world_model.models import GripTransitionAdapter
from training.world_model.train import _augment_tensor_batch, set_seed

from .common import DEEP_HOLDS, ORIGINAL, OUT, PREPARED, ROOT, SEEDS, SETTINGS, V2, WINNERS, digest, log, read, seal, verify, write
from .protocol import CODE, THRESHOLDS, inherited_splits, load_stage, verify_v2

MAIN = "rvq-v3"
CONTROL = "vq-v3-frozen-r"
ARMS = (MAIN, CONTROL, "nest-only")
STEPS = tuple(range(0, 601, 50))
BATCH_SIZES = (6, 3, 3, 4)
TRAIN_FOLDS = ("original_train", "existing_24_35_train", "v2_extra_train", "deep_train")


def verify_prior_models():
    verify(V2, read(V2 / "models/downstream-seal.json"))
    adapter = read(V2 / "models/adapter-seal.json")
    verify(V2, adapter["outputs"])
    verify(ROOT, adapter["sources"])


def load_prior_rvq(seed, device):
    bundle, checksum = original_bundle(seed, device)
    checkpoint = V2 / "models/rvq" / f"seed-{seed}.pt"
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    adapter = torch.load(V2 / "models/rvq" / f"adapter-seed-{seed}.pt", map_location="cpu", weights_only=True)
    if (model["seed"], model["arm"], model["base_bundle_sha256"]) != (seed, "rvq", checksum):
        raise ValueError("Unexpected v2 R/V/Q checkpoint")
    if (adapter["seed"], adapter["base_bundle_sha256"], adapter["reader_checkpoint_sha256"]) != (
        seed, checksum, digest(checkpoint)
    ):
        raise ValueError("Unexpected v2 R/G pairing")
    bundle["reader"].load_state_dict(model["reader"])
    replacement = GripTransitionAdapter(c_dim=4, z_dim=bundle["config"]["z_dim"]).to(device)
    replacement.load_state_dict(adapter["adapter"])
    bundle["adapter"] = replacement.eval().requires_grad_(False)
    head = SeatingHead(bundle).eval()
    head.load_state_dict(model["head"])
    return bundle, head, checksum


def draws_for(seed, train):
    return [
        np.random.default_rng([seed, k]).choice(
            [i for i, label in enumerate(dataset.labels) if label is not None], size=(600, size), replace=True)
        for k, (dataset, size) in enumerate(zip(train, BATCH_SIZES, strict=True))
    ]


@torch.no_grad()
def evaluate_deep(head, reader, data, study, device):
    codes = data.grip_codes(reader, device)
    branch = metrics(data.labels, branch_scores(head, data, codes))
    lookup = {(row["session_id"], row["setting"], row["grasp_offset_mm"]): data.index[row["trial_id"]]
              for row in study["trials"]}
    rows = []
    for block in study["blocks"]:
        sid = block["session_id"]
        margins, distances, scores = {}, {}, {}
        for setting in SETTINGS:
            idx = [lookup[sid, setting, hold] for hold in DEEP_HOLDS]
            nest = data.nest[idx].to(device).repeat(2, 1, 1, 1)
            grip = codes[idx].repeat_interleave(2, dim=0)
            probabilities = head(grip, nest).sigmoid().reshape(2, 2).mean(dim=1).tolist()
            scores[setting] = dict(zip(DEEP_HOLDS, probabilities, strict=True))
            win = WINNERS[setting]
            margins[setting] = scores[setting][win] - scores[setting][-win]
            distances[setting] = float((codes[idx[0]] - codes[idx[1]]).norm())
        rows.append(dict(session_id=sid, physical_support=block["physical_support"],
                         passed=block["physical_support"] and min(margins.values()) >= THRESHOLDS["deep_margin"],
                         margins=margins, scores=scores, reader_l2=distances))
    if head.nest_only and any(margin != 0 for row in rows for margin in row["margins"].values()):
        raise ValueError("Nest-only arm must tie on each common deep nest")
    return branch, rows


def evaluate(head, reader, datasets, device):
    head.eval()
    nominal = evaluate_nominal(head, reader, datasets.old, datasets.nominal, datasets.nominal_study, device)
    deep, blocks = evaluate_deep(head, reader, datasets.deep, datasets.deep_study, device)
    if deep["brier"] is None:
        raise ValueError("Deep development has no readable labels")
    return dict(
        old_dev_brier=nominal["old_dev_brier"], dev_4hold_brier=nominal["new_development"]["brier"],
        dev_deep_brier=deep["brier"], mean_brier=(2 * nominal["mean_brier"] + deep["brier"]) / 3,
        dev_4hold_passes=nominal["full_4hold_passes"], dev_deep_passes=sum(row["passed"] for row in blocks),
        min_L2_minus34_vs_minus12=nominal["min_L2_minus34_vs_minus12"],
        min_L2_deep_minus12_vs_deep_plus12=min(d for row in blocks for d in row["reader_l2"].values()),
        old_development=nominal["old_development"], dev_4hold=nominal["new_development"], dev_deep=deep,
        nominal_blocks=nominal["blocks"], deep_blocks=blocks,
    )


def rank(row):
    return (-(row["dev_4hold_passes"] + row["dev_deep_passes"]), row["mean_brier"], row["step"])


def passes(row):
    return (min(row["dev_4hold_passes"], row["dev_deep_passes"]) >= THRESHOLDS["model_blocks"]
            and row["old_dev_brier"] <= THRESHOLDS["old_brier"]
            and min(row["min_L2_minus34_vs_minus12"], row["min_L2_deep_minus12_vs_deep_plus12"])
            >= THRESHOLDS["min_reader_distance"])


def fit(seed, arm, datasets, draws, device):
    if arm == CONTROL:
        bundle, head, checksum = load_prior_rvq(seed, device)
    else:
        bundle, checksum = original_bundle(seed, device)
        head = SeatingHead(bundle, nest_only=arm == "nest-only")
    reader = bundle["reader"]
    head.requires_grad_(True)
    reader.requires_grad_(arm == MAIN)
    params = list(head.parameters())
    frozen = [("base_model", bundle["base_model"]), ("adapter", bundle["adapter"])]
    if arm == MAIN:
        params.extend(reader.parameters())
    else:
        frozen.append(("reader", reader))
    before = tensors(*frozen)
    set_seed(seed)
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    validation, chosen, selected = [], None, None
    for step in range(601):
        if step in STEPS:
            row = dict(step=step, **evaluate(head, reader, datasets, device))
            validation.append(row)
            if chosen is None or rank(row) < rank(chosen):
                chosen = row
                selected = {
                    name: {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
                    for name, module in (("head", head), ("reader", reader))
                }
        if step == 600:
            break
        (wrist, fingers, nest), label = pieces(step, datasets.train, draws, device)
        head.train()
        if arm == MAIN:
            reader.train()
            loss = vicreg(head, reader, wrist, fingers, nest, label)
        else:
            with torch.no_grad():
                codes = reader(wrist, fingers)
            loss = F.binary_cross_entropy_with_logits(head(codes, _augment_tensor_batch(nest, strong=True)), label)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.)
        optimizer.step()
    after = tensors(*frozen)
    if before != after:
        raise ValueError(f"Frozen tensors changed in {arm} seed {seed}")
    folder = OUT / "models" / arm
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"seed-{seed}.pt"
    with path.open("xb") as stream:
        torch.save(dict(seed=seed, arm=arm, base_bundle_sha256=checksum, **selected), stream)
    write(folder / f"seed-{seed}.json", dict(chosen=chosen, validation=validation,
                                            frozen_before=before, frozen_after=after, checkpoint_sha256=digest(path)))
    print(seed, arm, {key: chosen[key] for key in ("step", "dev_4hold_passes", "dev_deep_passes",
                                                    "old_dev_brier", "min_L2_deep_minus12_vs_deep_plus12")}, flush=True)
    return chosen


def prepared_inputs():
    prior = read(OUT / "precommit.json")
    verify(ROOT, prior["sources"])
    verify(OUT, prior["outputs"])
    verify_v2()
    verify_prior_models()
    inherited = inherited_splits()
    splits = read(OUT / "splits.json")
    if any(splits[part] != tids for part, tids in inherited.items()):
        raise ValueError("A v2-derived split has changed")
    for stage in ("deep_train", "dev_deep"):
        folder, _, sessions = load_stage(stage)
        completed(folder, sessions)
        terminal_labels(folder, sessions)
        ids = [job["trial_id"] for session in sessions for job in session["jobs"]]
        if splits[stage] != ids:
            raise ValueError("Prepared dataset does not match its reviewed manifest")
        physical = read(OUT / "results" / f"{stage}.json")
        verify(folder, physical["receipts"])
        if not physical["passed"]:
            raise ValueError("Stage 2 did not pass")
    return SimpleNamespace(
        train=[Samples(path, splits[part]) for path, part in
               zip((ORIGINAL, PREPARED, V2 / "extra_train", OUT / "deep_train"), TRAIN_FOLDS, strict=True)],
        old=Samples(ORIGINAL, splits["original_development"]),
        nominal=Samples(V2 / "dev_4hold", splits["v2_dev_4hold"]),
        nominal_study=read(V2 / "results/dev_4hold.json"),
        deep=Samples(OUT / "dev_deep", splits["dev_deep"]),
        deep_study=read(OUT / "results/dev_deep.json"),
    )


def run(device):
    datasets = prepared_inputs()
    models = OUT / "models"
    models.mkdir()
    sources = [CODE / f"{name}.py" for name in ("fit_downstream", "protocol", "common", "collect", "smoke", "review")]
    write(models / "fit-sources.json", seal(ROOT, [str(p.relative_to(ROOT)) for p in sources]))
    arms = {arm: {} for arm in (*ARMS, "rvq-v2")}
    for seed in SEEDS:
        bundle, head, _ = load_prior_rvq(seed, device)
        arms["rvq-v2"][str(seed)] = dict(step=0, **evaluate(head, bundle["reader"], datasets, device))
        draws = draws_for(seed, datasets.train)
        records = [[[ds.ids[i] for i in part] for part, ds in zip(step, datasets.train, strict=True)]
                   for step in zip(*draws, strict=True)]
        path = models / f"seed-{seed}-draws.json"
        write(path, records)
        expected = digest(path)
        for grid in draws:
            grid.flags.writeable = False
        for arm in ARMS:
            arms[arm][str(seed)] = fit(seed, arm, datasets, draws, device)
            if digest(path) != expected:
                raise ValueError("Paired draws changed across arms")
    passing = [seed for seed in SEEDS if passes(arms[MAIN][str(seed)])]
    write(OUT / "results/dev-downstream.json", dict(passed=len(passing) >= THRESHOLDS["passing_seeds"],
                                                   passing_seeds=passing, arms=arms))
    names = [str(p.relative_to(OUT)) for p in sorted(models.rglob("*")) if p.is_file()]
    write(models / "downstream-seal.json", seal(OUT, names + ["results/dev-downstream.json", "precommit.json"]))
    print("Gate 3 passing seeds", passing, flush=True)


if __name__ == "__main__":
    log("fit_downstream")
    torch.set_num_threads(1)
    run(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
