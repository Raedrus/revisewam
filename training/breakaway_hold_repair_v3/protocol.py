"""Freeze the smoke and expanded schedules before their respective acquisitions."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import random

from training.breakaway_hold_repair.protocol import prior, update_distinct
from training.guide_reversal.protocol import frozen_inputs, groups
from training.known_geometry_vq.protocol import ids

from .common import (
    BOUNDS, CANDIDATE_Z_M, COMMANDS, DEEP_HOLDS, GOAL, KNOWN, OUT, QUALIFICATION, ROOT,
    SETTINGS, STOP_GAPS, V2, digest, log, read, seal, verify, write,
)

CODE = Path(__file__).resolve().parent
STAGES = {"smoke": (473000, 1, 12), "deep_train": (473001, 8, 32), "dev_deep": (473002, 4, 16)}
THRESHOLDS = dict(
    depth_range_mm=[-13.5, -9.5], target_depth_mm=-11.5, top_y_range=[355, 375],
    train_arrived=30, train_readable=30, physical_blocks=3, four_hold_margin=.20,
    deep_margin=.25, model_blocks=3, old_brier=.08, min_reader_distance=.50,
    passing_seeds=2, adapter_cos=.95, adapter_mse=.08, adapter_min_distance=.50,
    first_pass_seats=20, cell_seats=3, median_margin=.25,
)


def key(*items):
    return sha256(repr(("breakaway-hold-repair-v3", *items)).encode()).hexdigest()[:20]


def design(stage, deep_z=None):
    seed, count, _ = STAGES[stage]
    heights = CANDIDATE_Z_M if stage == "smoke" else (deep_z,)
    if not set(heights) <= set(CANDIDATE_Z_M):
        raise ValueError("Unqualified prepared grasp height")
    rng = random.Random(seed)
    sessions = []
    for index in range(count):
        sid = key(seed, index)
        jitter = [round(rng.uniform(-bound, bound), 3) for bound in BOUNDS]
        jobs = [
            dict(trial_id=key(sid, setting, hold, z),
                 group=key(sid, hold, z) if stage == "smoke" else key(sid, hold),
                 side="right", carry_goal_pose=GOAL, reset_jitter=jitter, lip_x_mm=32, setting=setting,
                 negative_guide_abs_mm=neg, positive_guide_abs_mm=pos, magnitude_set_mm=[24, 35],
                 grasp_offset_mm=hold, grasp_z_m=z)
            for (setting, (neg, pos)), hold, z in product(SETTINGS.items(), DEEP_HOLDS, heights)
        ]
        rng.shuffle(jobs)
        sessions.append(dict(session_id=sid, split=stage, jobs=jobs))
    rng.shuffle(sessions)
    return sessions


def pickup_design():
    seed = 473004
    rng = random.Random(seed)
    scenes = []
    for reset in range(4):
        jitter = [round(rng.uniform(-bound, bound), 4) for bound in (3.5, 6., 8.)]
        for (setting, guides), (condition, gap) in product(SETTINGS.items(), STOP_GAPS.items()):
            sid = key(seed, reset, setting, condition)
            order = list(COMMANDS)
            rng.shuffle(order)
            scenes.append(dict(scene_id=sid, reset=reset, setting=setting, pickup_condition=condition,
                               stop_gap_mm=gap, reset_jitter=jitter, lip_x_mm=32,
                               guide_magnitudes_mm=list(guides), order=order,
                               branches={str(hold): key(sid, hold) for hold in COMMANDS}))
    rng.shuffle(scenes)
    return dict(randomization_seed=seed, count=72, scenes=scenes)


def pickup_ids(grid):
    scenes = grid["scenes"]
    scene_ids = {scene["scene_id"] for scene in scenes}
    return (scene_ids, scene_ids, {tid for scene in scenes for tid in scene["branches"].values()},
            {tuple(scene["reset_jitter"]) for scene in scenes})


def verify_v2():
    receipt = read(V2 / "results/verification.json")
    verify(ROOT, receipt["sources"])
    verify(V2, receipt["results"])
    verify(ROOT, read(V2 / "precommit.json")["sources"])
    verify(V2, read(V2 / "precommit.json")["outputs"])
    for stage in ("extra_train", "dev_4hold"):
        directory = V2 / stage
        verify(directory, read(directory / "manifest.sha256.json"))
        verify(directory, read(V2 / "results" / f"{stage}.json")["receipts"])
    verify(V2 / "prepickup", read(V2 / "prepickup/decisions.sha256.json"))
    return V2 / "results/verification.json"


def disjoint(plans, grid=None, deep_z=None):
    existing, paths = prior(include_smoke=True)
    for stage in ("extra_train", "dev_4hold"):
        path = V2 / stage / "audit/jobs.json"
        paths.append(path)
        existing = [a | b for a, b in zip(existing, ids(read(path)), strict=True)]
    previous_pickup = V2 / "prepickup/manifest.json"
    paths.append(previous_pickup)
    existing = [a | b for a, b in zip(existing, pickup_ids(read(previous_pickup)), strict=True)]
    for stage, sessions in plans.items():
        _, n, count = STAGES[stage]
        groups_per_block = 6 if stage == "smoke" else 2
        current = ids(sessions)
        if list(map(len, current)) != [n, n * groups_per_block, count, n] or sessions != design(stage, deep_z):
            raise ValueError(f"Unexpected prepared manifest for {stage}")
        existing = update_distinct(existing, current, stage)
    if grid is not None:
        if list(map(len, pickup_ids(grid))) != [24, 24, 72, 4] or grid != pickup_design():
            raise ValueError("Unexpected pre-pickup manifest")
        update_distinct(existing, pickup_ids(grid), "prepickup_eval")
    return paths


def save_stage(stage, sessions, source):
    folder = OUT / stage
    for part in ("logs", "audit", "scoring"):
        (folder / part).mkdir(parents=True)
    seed, _, count = STAGES[stage]
    manifest = dict(dataset=stage, count=count, randomization_seed=seed,
                    session_order=[s["session_id"] for s in sessions],
                    capture=source["capture"], breakaway=source["breakaway"], contract=source["contract"])
    write(folder / "manifest.json", manifest)
    write(folder / "groups.json", groups(sessions))
    write(folder / "audit/jobs.json", sessions)
    write(folder / "manifest.sha256.json", seal(folder, ["manifest.json", "groups.json", "audit/jobs.json"]))


def stage_seal(name, artifacts, sources, qualification):
    write(OUT / name, dict(outputs=seal(OUT, artifacts),
                          sources=seal(ROOT, [str(p.relative_to(ROOT)) for p in sources])
                          | qualification["source_sha256"], thresholds=THRESHOLDS))


def smoke():
    anchor = verify_v2()
    frozen_inputs()
    source = read(QUALIFICATION)
    verify(ROOT, source["source_sha256"])
    sessions = design("smoke")
    paths = disjoint({"smoke": sessions})
    OUT.mkdir()
    (OUT / "results").mkdir()
    save_stage("smoke", sessions, source)
    stage_seal("smoke-precommit.json", ["smoke/manifest.sha256.json"], paths + [anchor, QUALIFICATION]
               + [CODE / f"{name}.py" for name in ("common", "protocol", "collect", "smoke")], source)


def inherited_splits():
    known = read(KNOWN / "splits.json")
    verify(KNOWN, {"splits.json": read(KNOWN / "precommit.json")["files_sha256"]["splits.json"]})
    old = read(V2 / "splits.json")
    splits = {part: old[part] for part in ("original_train", "original_development", "existing_24_35_train")}
    for key, previous, count in (
        ("original_train", "original_train", 96), ("original_development", "original_development", 48),
        ("existing_24_35_train", "new_train", 64),
    ):
        if splits[key] != known[previous] or len(set(splits[key])) != count:
            raise ValueError(f"Inherited membership differs for {key}")
        for tid in splits[key]:
            verify(ROOT, known["inputs_sha256"][tid])
    for stage in ("extra_train", "dev_4hold"):
        from training.guide_reversal.review import completed, terminal_labels
        folder = V2 / stage
        sessions = read(folder / "audit/jobs.json")
        completed(folder, sessions)
        terminal_labels(folder, sessions)
        if old[stage] != [job["trial_id"] for session in sessions for job in session["jobs"]] or len(old[stage]) != 32:
            raise ValueError(f"Inherited v2 membership differs for {stage}")
        splits[f"v2_{stage}"] = old[stage]
    if len(set().union(*splits.values())) != 272:
        raise ValueError("Inherited Pool B folds overlap")
    return splits


def expanded():
    anchor = verify_v2()
    first = read(OUT / "smoke-precommit.json")
    verify(ROOT, first["sources"])
    verify(OUT, first["outputs"])
    gate = read(OUT / "results/smoke.json")
    verify(OUT, gate["review_sha256"])
    if not gate["passed"]:
        raise ValueError("Stage 1 did not qualify a height")
    z = gate["deep_z_m"]
    plans = {stage: design(stage, z) for stage in ("deep_train", "dev_deep")}
    grid = pickup_design()
    paths = disjoint({"smoke": read(OUT / "smoke/audit/jobs.json"), **plans}, grid, z)
    splits = inherited_splits()
    source = read(QUALIFICATION)
    for stage, sessions in plans.items():
        save_stage(stage, sessions, source)
        splits[stage] = [job["trial_id"] for session in sessions for job in session["jobs"]]
    write(OUT / "splits.json", splits)
    write(OUT / "prepickup_eval.json", grid)
    stage_seal("precommit.json", ["splits.json", "prepickup_eval.json", "results/smoke.json", "smoke-precommit.json",
                                 *[f"{s}/manifest.sha256.json" for s in plans]],
               paths + [anchor, QUALIFICATION, KNOWN / "splits.json", V2 / "splits.json"]
               + [CODE / f"{name}.py" for name in ("common", "protocol", "collect", "smoke", "review")], source)


def load_stage(stage):
    name = "smoke-precommit.json" if stage == "smoke" else "precommit.json"
    verify(OUT, read(OUT / name)["outputs"])
    folder = OUT / stage
    verify(folder, read(folder / "manifest.sha256.json"))
    sessions = read(folder / "audit/jobs.json")
    deep_z = None if stage == "smoke" else read(OUT / "results/smoke.json")["deep_z_m"]
    if sessions != design(stage, deep_z) or groups(sessions) != read(folder / "groups.json"):
        raise ValueError("Acquisition schedule differs from precommit")
    return folder, read(folder / "manifest.json"), sessions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "expanded"))
    args = parser.parse_args()
    if args.stage == "smoke":
        smoke()
    else:
        expanded()
    log("protocol")
