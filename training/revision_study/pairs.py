"""Frozen v3 membership and provisional, sensor-only development pairing.

Audit jobs supply group IDs and public conventions only. Neither labels nor
post-placement images participate in the inventory, distances or sampling.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from types import MappingProxyType
from typing import Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2 = "breakaway-hold-repair-v2"
V3 = "breakaway-hold-repair-v3"
A, B = "pool-a-v1", "pool-b-fixture-a-v1"
GUIDE = "guide-reversal-v1/practice/train"
SPLITS = ("train", "development")
MEMBERSHIP = {
    f"{V3}/models/pool-a-membership.json": "fe3d633ff675a80fe361d2c62c28eb86d0c9e88c41f315ca6156f9f5684dbbcb",
    f"{V3}/splits.json": "446bebefb865ed23cd8a7ad4314cfc0b194b5164bee458c2b1861ab92545c3fb",
}
# Snapshot anchors from the restored workspace. Each covers manifest, jobs,
# groups and only the selected trials' records, encoders and model images.
SOURCES = {
    A: "fc4bebe8b6634f3f40b4c996e7f7fbcda2a18062a478efebdbd6b33c8318114c",
    B: "1774c30fe18ed99d0081f0d56966a30546ad21968e15d52963a98648534c473e",
    GUIDE: "d1778e07af960f5b01bca274839a27b63cef46d52e3adfac3c140f1e7ccd9a05",
    f"{V2}/extra_train": "6b29df854959effd7f94a3f18c9b12599b494d115d6ea7c136bb1534f0e82066",
    f"{V2}/dev_4hold": "0d1b4d8ffefecce55177338e73c303097b0ae30b09716e6e8a4762eb48bd4ad5",
    f"{V3}/deep_train": "9ec4a7b29a77448293db3f5fd356156e477cf399d785a1755630a43ef8fb8592",
    f"{V3}/dev_deep": "2c0498cc7b812cafb9fa4ef33fc8d4f632cae5056df2c403fede44ef40be2be9",
}
LOADER = "f491223a2f6c69655b9599ba369dc20dea83c60f686c4e752a97b855da934a18"


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


@dataclass(frozen=True)
class Trial:
    trial_id: str
    source: str
    folder: Path
    split: str
    session: str
    group: str
    side: str
    goal: tuple[float, float, float]
    command: int | None
    sensor: str

    @property
    def stratum(self):
        return self.side, self.goal, self.sensor


def _validate(pickups, nests):
    seen = set()
    partitions = {}
    for collection in (pickups, nests):
        for tid, trial in collection.items():
            if tid != trial.trial_id or tid in seen or trial.split not in SPLITS:
                raise ValueError(f"Invalid or duplicate trial {tid}")
            seen.add(tid)
            for block in (trial.session, trial.group):
                if partitions.setdefault(block, trial.split) != trial.split:
                    raise ValueError(f"Block crosses splits: {block}")


@dataclass(frozen=True)
class Inventory:
    pickups: Mapping[str, Trial]
    nests: Mapping[str, Trial]

    def __post_init__(self):
        _validate(self.pickups, self.nests)
        for name in ("pickups", "nests"):
            object.__setattr__(self, name, MappingProxyType(dict(sorted(getattr(self, name).items()))))

    def summary(self):
        records = {}
        counts = {}
        for name, pool in (("pickups", self.pickups), ("nests", self.nests)):
            counts[name] = dict(Counter(t.split for t in pool.values()))
            records[name] = {tid: {k: v for k, v in asdict(t).items() if k != "folder"}
                             for tid, t in pool.items()}
        result = dict(counts=counts, records=records, membership_sha256=dict(MEMBERSHIP),
                      source_sha256=dict(SOURCES), loader_sha256=LOADER)
        return dict(result, digest=_digest(result))


def _source_rows(base, source, selected, sensor):
    folder = base / source
    manifest = _read(folder / "manifest.json")
    groups = _read(folder / "groups.json")
    jobs = _read(folder / "audit/jobs.json")
    published = {(stage, s["session_id"]): s for stage, sessions in groups.items() for s in sessions}
    hashes = {name: _hash(folder / name) for name in ("manifest.json", "groups.json", "audit/jobs.json")}
    files = ["record.json", "encoders.npz", *manifest["contract"]["model_images"]]
    rows = {}
    for session in jobs:
        sid, stage = session["session_id"], session["split"]
        block = published[stage, sid]
        if (sorted(block["trial_ids"]) != sorted(j["trial_id"] for j in session["jobs"])
                or set(block["groups"]) != {j["group"] for j in session["jobs"]}):
            raise ValueError(f"Job/group disagreement in {sid}")
        for job in session["jobs"]:
            tid = job["trial_id"]
            if tid not in selected:
                continue
            expected, split = selected[tid]
            path = folder / "trials" / tid
            record = _read(path / "record.json")
            goal = tuple(job["carry_goal_pose"])
            side = job["side"]
            command = job["grasp_offset_mm"] if source == A else None
            if (tid in rows or expected != stage or record["trial_id"] != tid
                    or tuple(record["carry_goal_pose"]) != goal
                    or goal != (0.34, {"left": -0.115, "right": 0.115}[side], 0.0)
                    or (source == A and (record["session_group"] != job["group"]
                                        or record["grasp_offset_mm"] != command))
                    or (source != A and record["matched_hold_group"] != job["group"])):
                raise ValueError(f"Trial provenance mismatch: {source}/{tid}")
            rows[tid] = Trial(tid, source, path, split, sid, job["group"], side, goal, command, sensor)
            for name in files:
                hashes[f"trials/{tid}/{name}"] = _hash(path / name)
    if rows.keys() != selected.keys() or _digest(hashes) != SOURCES[source]:
        raise ValueError(f"Membership or input hash mismatch: {source}")
    return rows


def inventory():
    base = ROOT / "outputs"
    for name, expected in MEMBERSHIP.items():
        if _hash(base / name) != expected:
            raise ValueError(f"Membership changed: {name}")
    a = _read(base / V3 / "models/pool-a-membership.json")
    b = _read(base / V3 / "splits.json")
    if a["sha256"] != _hash(base / A / "groups.json"):
        raise ValueError("Pool A group seal mismatch")
    selected = defaultdict(dict)
    seen = set()
    for source, stage, split, ids, count in (
        (A, "train", "train", a["trial_ids"]["train"], 144),
        (A, "development", "development", a["trial_ids"]["development"], 36),
        (B, "train", "train", b["original_train"], 96),
        (B, "development", "development", b["original_development"], 48),
        (GUIDE, "train", "train", b["existing_24_35_train"], 64),
        (f"{V2}/extra_train", "extra_train", "train", b["v2_extra_train"], 32),
        (f"{V2}/dev_4hold", "dev_4hold", "development", b["v2_dev_4hold"], 32),
        (f"{V3}/deep_train", "deep_train", "train", b["deep_train"], 32),
        (f"{V3}/dev_deep", "dev_deep", "development", b["dev_deep"], 16),
    ):
        if len(ids) != count or len(set(ids) - seen) != count:
            raise ValueError(f"Invalid membership for {source}/{stage}")
        seen.update(ids)
        selected[source].update({tid: (stage, split) for tid in ids})

    original = _read(base / A / "manifest.json")
    skills = original["skill_sha256"]
    for path, key in ((f"{B}/manifest.json", "skill_sha256"),
                      ("guide-reversal-v1/qualification/manifest.json", "skill_sha256"),
                      (f"{V2}/precommit.json", "sources"), (f"{V3}/precommit.json", "sources")):
        seals = _read(base / path)[key]
        if any(seals.get(k) != v for k, v in skills.items()):
            raise ValueError(f"Incompatible controller, camera or tool: {path}")
    if _hash(ROOT / "training/world_model/dataset.py") != LOADER:
        raise ValueError("Sensor preprocessing changed")
    convention = {k: original[k] for k in ("capture", "breakaway")}
    sensor = _digest(dict(**convention, skills=skills, loader=LOADER))
    pickups, nests = {}, {}
    for source, ids in selected.items():
        manifest = _read(base / source / "manifest.json")
        if any(manifest[k] != v for k, v in convention.items()):
            raise ValueError(f"Incompatible sensor conventions: {source}")
        (pickups if source == A else nests).update(_source_rows(base, source, ids, sensor))
    return Inventory(pickups, nests)


def _arrival(t):
    from training.world_model.dataset import (
        _finger_features_seq, _load_rgb, _pad_or_trim_hist, WRIST_HAND_CROP_FRAC,
    )
    image = _load_rgb(t.folder / "arrival-wrist.png", WRIST_HAND_CROP_FRAC)
    with np.load(t.folder / "encoders.npz", allow_pickle=False) as enc:
        q = enc["q_arrival_hist"]
        if q.ndim != 2 or q.shape[1] != 9 or not len(q) or not np.isfinite(q).all():
            raise ValueError(f"Invalid arrival history: {t.trial_id}")
        fingers = _finger_features_seq(_pad_or_trim_hist(q, 4))
    return image.reshape(3, 16, 8, 16, 8).mean((2, 4)).ravel(), fingers.ravel()


def _distances(features, refs, forbidden):
    # Work in row chunks to avoid forming the full pair x channel x pixel array.
    x = np.asarray(features, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite arrival")
    distances = np.empty(forbidden.shape)
    for start in range(0, len(x), 16):
        delta = x[start:start+16, None] - x[refs]
        distances[start:start+16] = np.sqrt(np.mean(delta**2, axis=-1))
    distances[forbidden] = np.inf
    nearest = distances[refs].min(axis=1)
    nonzero = nearest[nearest > 0]
    if not len(nonzero) or not np.isfinite(nearest).all():
        raise ValueError("Cannot establish an independent, nondegenerate training scale")
    return distances, float(np.median(nonzero))


def support(data):
    """Diagnostic rule v1. All calibration rows are prepared training holds.

    Calibrate each modality by its median positive nearest-neighbor RMS across
    training sessions. Use the 95th percentile of the combined leave-session-out
    nearest distances. Held-out placement coverage is diagnostic only.
    """
    strata = defaultdict(list)
    for t in (*data.nests.values(), *data.pickups.values()):
        strata[t.stratum].append(t)
    report = dict(rule="v1-rgb16-fingers4-equal-rms-leave-session-out-p95",
                  inventory_digest=data.summary()["digest"], pickups={}, nests={}, strata=[],
                  counts={}, exclusions=[])
    for (side, goal, sensor), trials in sorted(strata.items()):
        refs = [i for i, t in enumerate(trials) if t.split == "train" and t.trial_id in data.nests]
        info = dict(side=side, goal=goal, sensor=sensor, training_references=len(refs))
        report["strata"].append(info)
        if len({trials[i].session for i in refs}) < 2:
            info["reason"] = "insufficient_training_sessions"
            for t in trials:
                key = "pickups" if t.trial_id in data.pickups else "nests"
                report[key][t.trial_id] = dict(eligible=False, reason=info["reason"])
            continue
        rgb, fingers = zip(*(_arrival(t) for t in trials))
        sessions = np.array([t.session for t in trials])
        forbidden = np.equal.outer(sessions, sessions[refs])
        image_d, image_scale = _distances(rgb, refs, forbidden)
        finger_d, finger_scale = _distances(fingers, refs, forbidden)
        distances = np.sqrt(((image_d/image_scale)**2 + (finger_d/finger_scale)**2) / 2)
        nearest = distances.argmin(axis=1)
        threshold = float(np.quantile(distances[refs].min(axis=1), .95, method="linear"))
        info.update(rgb_scale=image_scale, finger_scale=finger_scale, threshold=threshold)
        for i, (t, col) in enumerate(zip(trials, nearest)):
            value = float(distances[i, col])
            key = "pickups" if t.trial_id in data.pickups else "nests"
            report[key][t.trial_id] = dict(
                eligible=value <= threshold, reason=None if value <= threshold else "outside_support",
                reference_id=trials[refs[col]].trial_id, distance=value, threshold=threshold,
                rgb_rms=float(image_d[i, col]), finger_rms=float(finger_d[i, col]),
            )

    for key, pool in (("pickups", data.pickups), ("nests", data.nests)):
        report["counts"][key] = {}
        for split in SPLITS:
            subset = [t for t in pool.values() if t.split == split]
            retained = sum(report[key][t.trial_id]["eligible"] for t in subset)
            report["counts"][key][split] = dict(total=len(subset), retained=retained)
            for side, goal, cmd in sorted({(t.side, t.goal, t.command) for t in subset}):
                ids = [t.trial_id for t in subset if (t.side, t.goal, t.command) == (side, goal, cmd)]
                excluded = [tid for tid in ids if not report[key][tid]["eligible"]]
                report["exclusions"].append(dict(pool=key, split=split, side=side, goal=goal,
                                                  command=cmd, total=len(ids), retained=len(ids)-len(excluded),
                                                  excluded_ids=excluded))
    return dict(report, digest=_digest(report))


def schedule(data, support_report, *, seed, teacher_digest, split, epochs=1, batch_size=16):
    """One draw per supported pickup per epoch, with a partial final batch.

    Rejections encode the Cartesian products of pickup and nest ID lists.
    Exclude cross-partition parents before enumeration. Prepared placement
    coverage never gates nest selection, only pickup support gates queries.
    """
    if (split not in SPLITS or type(seed) is not int or seed not in (0, 1, 2)
            or type(epochs) is not int or epochs < 1 or type(batch_size) is not int or batch_size < 1
            or not isinstance(teacher_digest, str) or not re.fullmatch("[0-9a-f]{64}", teacher_digest)):
        raise ValueError("Invalid schedule configuration")
    digest = support_report["digest"]
    identity = data.summary()["digest"]
    if (support_report["inventory_digest"] != identity
            or digest != _digest({k: v for k, v in support_report.items() if k != "digest"})
            or support_report["pickups"].keys() != data.pickups.keys()):
        raise ValueError("Support or inventory mismatch")
    nests = [t for t in data.nests.values() if t.split == split]
    options = {}
    rejected = defaultdict(list)
    for t in data.pickups.values():
        if t.split != split:
            continue
        state = support_report["pickups"][t.trial_id]
        if not state["eligible"]:
            rejected[state["reason"], tuple(n.trial_id for n in nests)].append(t.trial_id)
            continue
        compatible = [n.trial_id for n in nests if n.stratum == t.stratum]
        incompatible = tuple(n.trial_id for n in nests if n.stratum != t.stratum)
        if incompatible:
            rejected["incompatible_side_goal_or_sensor", incompatible].append(t.trial_id)
        if compatible:
            options[t.trial_id] = compatible
        else:
            rejected["no_compatible_nest", ()].append(t.trial_id)

    rng = random.Random(f"revision-study-v1/{split}/{seed}")
    rows = []
    for epoch in range(epochs):
        order = list(options)
        rng.shuffle(order)
        for pickup in order:
            rows.append(dict(epoch=epoch, pickup_id=pickup, nest_id=rng.choice(options[pickup]),
                             augmentation_seed=rng.getrandbits(32), teacher_digest=teacher_digest))
    steps = math.ceil(len(options) / batch_size)
    result = dict(split=split, seed=seed, teacher_digest=teacher_digest, inventory_digest=identity,
                  support_digest=digest, epochs=epochs, batch_size=batch_size, steps_per_epoch=steps,
                  steps=steps*epochs, eligible_pickups=list(options), rows=rows,
                  rejections=[dict(reason=why, pickup_ids=ids, nest_ids=list(others))
                              for (why, others), ids in rejected.items()])
    return dict(result, digest=_digest(result))
