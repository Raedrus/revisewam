"""Read-only archived transfer diagnostic and frozen sensor inference."""
from copy import deepcopy
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import torch

from training.guide_reversal.model_eval import SeatingHead
from training.world_model.dataset import (
    GRASP_SCALE_MM, PICKUP_WS_CROP_FRAC, WRIST_HAND_CROP_FRAC, WRIST_START_CROP_FRAC,
    _finger_features_seq, _load_rgb, _pad_or_trim_hist,
)
from training.world_model.eval_transfer import _score_prepickup_methods, load_bundle
from training.world_model.metrics import auroc, brier_score
from training.world_model.models import GripTransitionAdapter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/fixture-b-zeroshot-v1"
ARCHIVE = ROOT / "outputs/sealed-transfer-v1"
WM = ROOT / "outputs/wm-full-v1"
MODELS = {"rvq-v3": ("breakaway-hold-repair-v3", "rvq-v3"),
          "rvq-v2": ("breakaway-hold-repair-v2", "rvq")}
COMMANDS = (-12, 12, 32)
SEEDS = (0, 1, 2)
MODES = ("weighted", "seat")
EXPECTED = {"B": (16, 11, [6, 7, 9]), "C": (6, 6, [0, 0, 0])}
ARCHIVED_METHODS = (*MODELS, "original")
START_RGB = ("start-workspace.png", "start-wrist.png", "prepickup-nest-crop.png")
DEVICE = torch.device("cpu")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(root, hashes):
    for name, expected in hashes.items():
        if digest(root / name) != expected:
            raise ValueError(f"SHA-256 mismatch: {root / name}")


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def verify_archives():
    seals = [ARCHIVE / "freeze.json", ARCHIVE / "decisions.sha256.json",
             WM / "checkpoint_verification.json"]
    verify(ROOT, read(seals[0]))
    verify(ARCHIVE, read(seals[1]))
    ckpts = {f"seed_{row['seed']}/bundle.pt": row["sha256"] for row in read(seals[2])}
    if len(ckpts) != len(SEEDS):
        raise ValueError("Incomplete base checkpoint seal")
    verify(WM, ckpts)
    for dirname, _ in MODELS.values():
        folder = ROOT / "outputs" / dirname
        paths = [folder / f for f in ("results/verification.json", "models/adapter-seal.json",
                                       "models/downstream-seal.json")]
        verification, adapter, downstream = map(read, paths)
        verify(ROOT, verification["sources"])
        verify(folder, verification["results"])
        verify(ROOT, adapter["sources"])
        verify(folder, adapter["outputs"])
        verify(folder, downstream)
        seals.extend(paths)
    return {str(path.relative_to(ROOT)): digest(path) for path in seals}


def model_paths(method, seed):
    dirname, arm = MODELS[method]
    folder = ROOT / "outputs" / dirname / "models" / arm
    return folder / f"seed-{seed}.pt", folder / f"adapter-seed-{seed}.pt"


def load_models(seed):
    path = WM / f"seed_{seed}/bundle.pt"
    base_sha = digest(path)
    bundle = load_bundle(path, DEVICE)
    cfg = bundle["config"]
    if bundle["seed"] != seed or cfg["use_base_z"] or cfg["c_dim"] != 4:
        raise ValueError(f"Unexpected frozen bundle configuration for seed {seed}")
    models = {"original": (SeatingHead(bundle), bundle["reader"], bundle["adapter"])}
    for name, (_, arm) in MODELS.items():
        model_path, adapter_path = model_paths(name, seed)
        model = torch.load(model_path, map_location=DEVICE, weights_only=True)
        state = torch.load(adapter_path, map_location=DEVICE, weights_only=True)
        if (model["seed"], model["arm"], model["base_bundle_sha256"]) != (seed, arm, base_sha):
            raise ValueError(f"{name} head pairing mismatch for seed {seed}")
        if (state["seed"], state["base_bundle_sha256"], state["reader_checkpoint_sha256"]) != (
            seed, base_sha, digest(model_path)
        ):
            raise ValueError(f"{name} adapter pairing mismatch for seed {seed}")
        head, reader = deepcopy(models["original"][:2])
        head.load_state_dict(model["head"])
        reader.load_state_dict(model["reader"])
        adapter = GripTransitionAdapter(c_dim=cfg["c_dim"], z_dim=cfg["z_dim"])
        adapter.load_state_dict(state["adapter"])
        models[name] = (head, reader, adapter)
    for modules in models.values():
        for module in modules:
            module.eval().requires_grad_(False)
    return bundle, models


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def start_batch(folder, goal):
    with np.load(folder / "encoders.npz", allow_pickle=False) as enc:
        q, tip = (tensor(enc[k]) for k in ("q_start", "tip_start"))
    values = {
        "ws_pickup": tensor(_load_rgb(folder / START_RGB[0], PICKUP_WS_CROP_FRAC)),
        "wr_start": tensor(_load_rgb(folder / START_RGB[1], WRIST_START_CROP_FRAC)),
        "nest_crop": tensor(_load_rgb(folder / START_RGB[2])),
        "q_start": q,
        "tip_start": tip,
        "carry_goal": tensor(goal),
    }
    return {k: torch.stack([v] * len(COMMANDS)) for k, v in values.items()} | {
        "grasp_cmd": tensor([[a / GRASP_SCALE_MM] for a in COMMANDS])
    }


def arrival_batch(dirs):
    images, fingers = [], []
    for folder in dirs:
        images.append(_load_rgb(folder / "arrival-wrist.png", WRIST_HAND_CROP_FRAC))
        with np.load(folder / "encoders.npz", allow_pickle=False) as enc:
            fingers.append(_finger_features_seq(_pad_or_trim_hist(enc["q_arrival_hist"])))
    return tensor(np.stack(images)), tensor(np.stack(fingers))


@torch.inference_mode()
def score_sensors(models, batch, arrival=None):
    bundle, rvq = models
    scores = _score_prepickup_methods(bundle, batch, DEVICE)
    scores["original"] = scores.pop("world_model_revision")
    base = bundle["base_model"]
    ws, wr, q, tip, cmd, goal, nest = (batch[k] for k in (
        "ws_pickup", "wr_start", "q_start", "tip_start", "grasp_cmd", "carry_goal", "nest_crop"
    ))
    z = base.encode_start(ws, wr, q, tip)
    roll = base.rollout(z, cmd, goal)
    lift, carried = (roll[k].sigmoid().flatten() for k in ("logit_lift", "logit_arr"))
    transport = lift * carried
    for name in MODELS:
        head, _, adapter = rvq[name]
        grip = adapter.rollout(ws, wr, q, z, roll["z_lift"], cmd, goal)["c_arr_hat"]
        p = head(grip, nest).sigmoid()
        scores[name] = {"seat_prob": p.numpy(), "joint_prob": (transport * p).numpy()}
    forecast = {name: {"seat": row["seat_prob"].tolist(), "weighted": row["joint_prob"].tolist()}
                for name, row in scores.items()}
    observed = {}
    # Only the grip code is replaced. Forecast transport weights stay fixed.
    if arrival is not None:
        for name, (head, reader, _) in rvq.items():
            grip = reader(*arrival)
            p = head(grip, nest).sigmoid()
            observed[name] = {"seat": p.tolist(), "weighted": (transport * p).tolist(),
                              "r_code": grip.tolist()}
    return forecast, observed


def choices(scores):
    return {mode: COMMANDS[int(np.argmax(scores[mode]))] for mode in MODES}


def summarize(rows, methods, label):
    summary = {}
    for point in ("forecast", "observed_arrival"):
        summary[point] = {}
        for method in methods:
            summary[point][method] = {}
            for seed in SEEDS:
                sample = [row for row in rows if method in row["seeds"][str(seed)][point]]
                if not sample:
                    continue
                y = [int(status == "seated") for row in sample for status in row[label]]
                summary[point][method][str(seed)] = {}
                for mode in MODES:
                    rank = [row["seeds"][str(seed)][point][method][mode] for row in sample]
                    indices = [int(np.argmax(vals)) for vals in rank]
                    p = [p for three in rank for p in three]
                    summary[point][method][str(seed)][mode] = {
                        "seats": sum(row[label][i] == "seated" for row, i in zip(sample, indices, strict=True)),
                        "auroc": auroc(y, p), "brier": brier_score(y, p),
                    }
    return summary


def archive_scene(fixture, job, models, sealed, common):
    group = job["group"]
    dirs = [fixture / "trials" / job["trials"][str(cmd)] for cmd in COMMANDS]
    for filename in START_RGB:
        for folder in dirs:
            verify(folder, {filename: common[f"{group}/{filename}"]})
    goals = []
    for command, folder in zip(COMMANDS, dirs, strict=True):
        with np.load(folder / "encoders.npz", allow_pickle=False) as enc:
            q = enc["q_start"].tobytes() + enc["tip_start"].tobytes()
        if sha256(q).hexdigest() != common[f"{group}/encoders"]:
            raise ValueError(f"Archived common encoders differ for {folder}")
        record = read(folder / "record.json")
        if record["grasp_offset_mm"] != command:
            raise ValueError(f"Wrong public command for {folder}")
        goals.append(record["carry_goal_pose"])
    if any(goal != goals[0] for goal in goals):
        raise ValueError(f"Goal differs within {group}")
    batch = start_batch(dirs[0], goals[0])
    arrival = arrival_batch(dirs)
    seeds = {}
    for seed, model in models.items():
        forecast, observed = score_sensors(model, batch, arrival)
        forecast = {name: forecast[name] for name in ARCHIVED_METHODS}
        original = sealed[seed]["scenes"][group]["choices"]["world_model_revision"]["chosen_grasp_mm"]
        if original != choices(forecast["original"])["weighted"]:
            raise ValueError(f"{fixture.name}/{group}, seed {seed}: published choice {original} differs")
        seeds[str(seed)] = {
            point: {name: row | {"choices": choices(row)} for name, row in scores.items()}
            for point, scores in (("forecast", forecast), ("observed_arrival", observed))
        }
    labels = [read(folder / "labels.json")["visual_seat"] for folder in dirs]
    if not set(labels) <= {"seated", "missed"}:
        raise ValueError(f"Unexpected blind labels at {fixture.name}/{group}: {labels}")
    return {k: job[k] for k in ("group", "side", "lip", "condition", "reset")} | {
        "labels": labels, "seeds": seeds,
        "seated_commands": [c for c, verdict in zip(COMMANDS, labels, strict=True) if verdict == "seated"],
    }


def table(result):
    lines = ["| Fixture | Method | Point | Rank | Seats by seed | AUROC by seed | Brier by seed |",
             "|---|---|---|---|---|---|---|"]
    for fx, data in result["fixtures"].items():
        for point, methods in data["summary"].items():
            for method, seeds in methods.items():
                for mode in MODES:
                    rows = [seeds[str(seed)][mode] for seed in SEEDS]
                    seats = " / ".join(str(r["seats"]) for r in rows)
                    auc = " / ".join(f"{r['auroc']:.3f}" for r in rows)
                    brier = " / ".join(f"{r['brier']:.3f}" for r in rows)
                    lines.append(f"| {fx} | {method} | {point} | {mode} | {seats} of {len(data['scenes'])} | {auc} | {brier} |")
    return lines


def main():
    torch.set_num_threads(1)
    result = {"fixtures": {}, "seals": verify_archives(), "commands_mm": COMMANDS}
    models = {seed: load_models(seed) for seed in SEEDS}
    for fx, (count, expected_oracle, original) in EXPECTED.items():
        root = ARCHIVE / fx
        sealed = {seed: read(root / f"seed_{seed}/sealed_choices.json") for seed in SEEDS}
        common = read(root / "common-inputs.json")
        jobs = read(root / "manifest.json")["scenes"]
        rows = [archive_scene(root, job, models, sealed, common) for job in jobs]
        summary = summarize(rows, ARCHIVED_METHODS, "labels")
        counts = [summary["forecast"]["original"][str(s)]["weighted"]["seats"] for s in SEEDS]
        oracle = sum(bool(row["seated_commands"]) for row in rows)
        passed = (len(rows), oracle, counts) == (count, expected_oracle, original)
        result["fixtures"][fx] = {"oracle": oracle, "summary": summary, "scenes": rows,
                                   "original_reproduction": counts, "passed": passed}
    result["passed"] = all(row["passed"] for row in result["fixtures"].values())
    path = OUT / "diagnosis"
    write(path / "archived_bc.json", result)
    lines = ["# Archived Fixture B/C diagnosis", "",
             *table(result), "", "The executed oracle was 11/16 on B and 6/6 on C.",
             "Weighted observed-arrival scores retain forecast transport probabilities.",
             "Blind RGB seating labels and complete per-scene command probabilities are in [archived_bc.json](archived_bc.json).",
             f"Original reproduction gate {'passed' if result['passed'] else 'failed'}.", ""]
    with (path / "DIAGNOSIS.md").open("x") as stream:
        stream.write("\n".join(lines))
    if not result["passed"]:
        raise ValueError("Archived original reproduction gate failed")
    print({fx: values["original_reproduction"] for fx, values in result["fixtures"].items()}, flush=True)


if __name__ == "__main__":
    main()
