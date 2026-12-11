"""Freeze the known reversal and its optimizer, development, and locked splits."""
from collections import Counter
from itertools import product
from pathlib import Path
import random

from training.guide_reversal.protocol import (
    BOUNDS, GOAL, HOLDS, MODEL, ORIGINAL, PYTHON, ROOT, digest, frozen_inputs,
    geometry, groups, read, record_command, seal, verify, write,
)
from training.guide_reversal.review import completed, terminal_labels
from training.world_model.dataset import PoolBDataset
from training.world_model.train import full_pool_split

OUT = ROOT / "outputs/known-geometry-vq-v1"
V1 = ROOT / "outputs/guide-reversal-v1"
PRACTICE = V1 / "practice/train"
CODE = Path(__file__).resolve().parent
SELECT = dict(lip_x_mm=32, comparison=["IO", "OI"], negative_wins="OI", positive_wins="IO",
              change="two-end redistribution")
STAGES = {"development": (471801, 4), "locked": (471802, 8)}
SEEDS = (0, 1, 2)
ARMS = ("original", "vq", "original-only", "nest-only")
CAPTURE = "qualification/smoke/verification.json"
PLAN = "plans/known-geometry-vq-repair.md"
COMMANDS = (-12, 12, 32)


def key(*values):
    import hashlib
    return hashlib.sha256(repr(("known-geometry-vq-v1", *values)).encode()).hexdigest()[:20]


def design(stage):
    seed, blocks = STAGES[stage]
    rng = random.Random(seed)
    sessions = []
    for block in range(blocks):
        sid = key(seed, block)
        jitter = [round(rng.uniform(-extent, extent), 3) for extent in BOUNDS]
        jobs = []
        for setting, hold in product(SELECT["comparison"], HOLDS):
            n, p = geometry(24, 35)[setting]
            jobs.append(dict(trial_id=key(sid, setting, hold), group=key(sid, hold), side="right",
                             carry_goal_pose=GOAL, reset_jitter=jitter, lip_x_mm=32, setting=setting,
                             negative_guide_abs_mm=n, positive_guide_abs_mm=p, magnitude_set_mm=[24, 35],
                             grasp_offset_mm=hold))
        rng.shuffle(jobs)
        sessions.append(dict(session_id=sid, split=stage, jobs=jobs))
    rng.shuffle(sessions)
    return sessions


def pickup_grid():
    rng = random.Random(471803)
    scenes = []
    for block in range(2):
        # Published B/C breakaway evaluation jitter bounds.
        jitter = [round(rng.uniform(-extent, extent), 4) for extent in (3.5, 6., 8.)]
        for setting, (condition, gap) in product(SELECT["comparison"], (("free", None), ("close", .8), ("far", 40.))):
            sid = key(471803, block, setting, condition)
            order = list(COMMANDS)
            rng.shuffle(order)
            scenes.append(dict(scene_id=sid, reset=block, setting=setting, pickup_condition=condition,
                               stop_gap_mm=gap, reset_jitter=jitter, lip_x_mm=32,
                               guide_magnitudes_mm=list(geometry(24, 35)[setting]), order=order,
                               branches={str(hold): key(sid, hold) for hold in COMMANDS}))
    rng.shuffle(scenes)
    return dict(seed=471803, count=36, scenes=scenes)


def ids(collection):
    return (
        {session["session_id"] for session in collection},
        {job["group"] for session in collection for job in session["jobs"]},
        {job["trial_id"] for session in collection for job in session["jobs"]},
        {tuple(job["reset_jitter"]) for session in collection for job in session["jobs"]},
    )


def prior_identities():
    archive = ROOT / "outputs"
    paths = sorted(set(archive.glob("*/audit/jobs.json")) | set(V1.rglob("audit/jobs.json"))
                   | set((archive / "fixture-a-first-reset-qualification-v2").glob("*/audit/jobs.json")))
    collections = [read(path) for path in paths if OUT not in path.parents]
    existing = [set().union(*parts) for parts in zip(*(ids(rows) for rows in collections), strict=True)]
    for path in sorted(archive.glob("mini-pilot-*/jobs.audit.json")):
        rows = [job for batch in read(path).values() for job in batch]
        existing[1].update(job["group"] for job in rows)
        existing[2].update(job["trial_id"] for job in rows)
        existing[3].update(tuple(job["reset_jitter"]) for job in rows)
        paths.append(path)
    for path in sorted((archive / "sealed-transfer-v1").glob("*/manifest.json")):
        for scene in read(path)["scenes"]:
            existing[1].add(scene["group"])
            existing[2].update(scene["trials"].values())
            existing[3].add(tuple(scene["jitter"]))
        paths.append(path)
    return tuple(existing), paths


def disjoint(collections, grid, existing):
    all_sets = list(existing)
    for stage, sessions in collections.items():
        n = STAGES[stage][1]
        current = ids(sessions)
        if [len(values) for values in current] != [n, 2*n, 4*n, n]:
            raise ValueError(f"Invalid unique counts in {stage}")
        if sessions != design(stage):
            raise ValueError(f"Manifest differs from the frozen design for {stage}")
        if any(a & b for a,b in zip(all_sets,current,strict=True)):
            raise ValueError(f"Prior or concurrent reset/session/group/trial collision in {stage}")
        all_sets = [a | b for a,b in zip(all_sets,current,strict=True)]
    scenes = grid["scenes"]
    scene_ids = {j["scene_id"] for j in scenes}
    scenes_as_sets = (scene_ids, scene_ids, {tid for j in scenes for tid in j["branches"].values()},
                      {tuple(j["reset_jitter"]) for j in scenes})
    if [len(values) for values in scenes_as_sets] != [12,12,36,2] or grid != pickup_grid():
        raise ValueError("Invalid pre-pickup scene or branch design")
    if any(a & b for a,b in zip(all_sets,scenes_as_sets,strict=True)):
        raise ValueError("Conditional pre-pickup grid overlaps prior identities")


def original_and_practice():
    original = PoolBDataset(ORIGINAL, include_unknown=True)
    _, _, membership = full_pool_split(original, "matched_hold_group", .2)
    original_labels = {row["trial_id"]: label for _, row, label in original.entries}
    original_ids = membership["trial_ids"]
    for split, count in (("train", 32), ("development", 16)):
        labels = Counter(original_labels[tid] for tid in original_ids[split])
        if labels != {"seated": count, "missed": count*2}:
            raise ValueError(f"Unexpected original calibration for {split}: {labels}")
    verify(PRACTICE, read(PRACTICE / "manifest.sha256.json"))
    sessions = read(PRACTICE / "audit/jobs.json")
    if groups(sessions) != read(PRACTICE / "groups.json"):
        raise ValueError("Practice published groups changed")
    completed(PRACTICE, sessions)
    labels = terminal_labels(PRACTICE, sessions)
    prior = read(V1 / "results/train.json")
    published = {row["trial_id"]: row for row in prior["trials"]}
    retained = []
    sources = {}
    for session in sessions:
        jobs = [job for job in session["jobs"] if job["magnitude_set_mm"] == [24, 35]]
        if len(jobs) != 8 or {(j["setting"],j["grasp_offset_mm"]) for j in jobs} != set(
            product(geometry(24,35), HOLDS)
        ):
            raise ValueError("Incomplete training block at the confirmed geometry")
        for j in jobs:
            tid = j["trial_id"]
            if any(published[tid][k] != v for k,v in j.items()) or published[tid]["label"] != labels[tid]:
                raise ValueError("Published trial ID, command, or label disagrees with the training source")
            if published[tid]["session_id"] != session["session_id"]:
                raise ValueError("Training session mismatch")
            retained.append(tid)
            sources[tid] = label_artifacts(PRACTICE, tid)
    if len(sessions) != 8 or len(set(retained)) != 64 or len(labels) != 128 or Counter(
        labels[tid] for tid in retained
    ) != {"seated": 32, "missed": 32}:
        raise ValueError("Unexpected exact practice subset")
    for split in ("train", "development"):
        sources.update({tid: label_artifacts(ORIGINAL, tid) for tid in original_ids[split]})
    if set(retained) & (set(original_ids["train"]) | set(original_ids["development"])):
        raise ValueError("Practice and original split IDs overlap")
    return dict(original_train=original_ids["train"], original_development=original_ids["development"],
                new_train=sorted(retained), excluded_26_33=sorted(set(labels)-set(retained)),
                original_groups_sha256=membership["sha256"], inputs_sha256=sources,
                label_counts={"original_train": {"seated":32,"missed":64},
                              "original_development": {"seated":16,"missed":32},
                              "new_train": {"seated":32,"missed":32}})


def label_artifacts(folder, tid):
    trial = folder / "trials" / tid
    return {str((trial / name).relative_to(ROOT)): digest(trial / name) for name in
            ("record.json", "encoders.npz", "labels.json", "arrival-wrist.png", "prepickup-nest-crop.png")}


def precommit():
    frozen_inputs()
    old = read(V1 / "qualification/manifest.json")
    verify(ROOT, old["source_sha256"])
    smoke = read(V1 / CAPTURE)
    if not smoke["passed"] or smoke["startup"] != [6, 30, 8]:
        raise ValueError("Missing passed V1 capture contract")
    verify(V1 / "qualification/smoke", smoke["files_sha256"])
    confirmation = read(V1 / "results/confirmation.json")
    if not confirmation["passed"] or confirmation["selection"] != SELECT:
        raise ValueError("Expected prior physical contrast is absent")
    sources = original_and_practice()
    collections = {name: design(name) for name in STAGES}
    grid = pickup_grid()
    existing, paths = prior_identities()
    disjoint(collections, grid, existing)
    sources.update({split: [job["trial_id"] for session in sessions for job in session["jobs"]]
                    for split,sessions in collections.items()})
    names = [PLAN] + [str(p.relative_to(ROOT)) for p in paths]
    names += [str(p.relative_to(ROOT)) for p in sorted(CODE.glob("*.py"))]
    names += [str(p.relative_to(ROOT)) for p in (V1 / CAPTURE, V1 / "results/confirmation.json",
               V1 / "results/development-gate.json", V1 / "results/final-verification.json",
               V1 / "results/REPORT.md", MODEL / "checkpoint_verification.json")]
    source_seal = seal(ROOT, names) | old["source_sha256"]
    OUT.mkdir()
    (OUT / "results").mkdir()
    write(OUT / "splits.json", sources)
    write(OUT / "prepickup-grid.json", grid)
    for stage,sessions in collections.items():
        dest = OUT / stage
        for sub in ("audit", "scoring", "logs"):
            (dest / sub).mkdir(parents=True, exist_ok=True)
        manifest = dict(dataset=stage, count=4*len(sessions), session_count=len(sessions),
                        selection=SELECT, randomization_seed=STAGES[stage][0], capture=old["capture"],
                        breakaway=old["breakaway"], contract=old["contract"],
                        session_order=[session["session_id"] for session in sessions])
        write(dest / "manifest.json", manifest)
        write(dest / "groups.json", groups(sessions))
        write(dest / "audit/jobs.json", sessions)
        write(dest / "manifest.sha256.json", seal(dest, ["manifest.json","groups.json","audit/jobs.json"]))
    write(OUT / "precommit.json", dict(
        source_sha256=source_seal, checkpoints=read(MODEL / "checkpoint_verification.json"),
        files_sha256=seal(OUT, ["splits.json", "prepickup-grid.json", *[f"{s}/manifest.sha256.json" for s in STAGES]]),
        gates=dict(development_physical=[3,4], development_model=[3,4], locked_physical=[6,8],
                   locked_model=[6,8], passing_seeds=2, same_hold_tolerance_mm=3, strict_probability_margin=1e-7),
        fitting=dict(updates=300, eval_steps=list(range(0,301,50)), lr=.0003, weight_decay=.0001,
                     batch_size=16, original_draws=8, new_draws=8, arms=ARMS, seeds=SEEDS)))
    record_command(OUT, [PYTHON, "-m", "training.known_geometry_vq.protocol"])
    print({"split_counts":{k:len(sources[k]) for k in ("original_train","original_development","new_train","development","locked")},
           "disjoint_prior_manifests": len(paths), "precommit_sha256": digest(OUT / "precommit.json")})


def load_stage(stage):
    verify(OUT, read(OUT / "precommit.json")["files_sha256"])
    folder = OUT / stage
    verify(folder, read(folder / "manifest.sha256.json"))
    jobs = read(folder / "audit/jobs.json")
    manifest = read(folder / "manifest.json")
    if jobs != design(stage) or read(folder / "groups.json") != groups(jobs) or manifest["selection"] != SELECT:
        raise ValueError(f"Changed precommitted design for {stage}")
    return folder, manifest, jobs


if __name__ == "__main__":
    precommit()
