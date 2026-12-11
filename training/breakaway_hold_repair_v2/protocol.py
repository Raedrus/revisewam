"""Verify v1 evidence and precommit disjoint v2 acquisition and validation splits."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import random

from training.breakaway_hold_repair.protocol import prior, update_distinct
from training.guide_reversal.protocol import frozen_inputs, groups
from training.known_geometry_vq.protocol import ids

from .common import (BOUNDS, COMMANDS, GOAL, HOLDS, KNOWN, OUT, QUALIFICATION, ROOT,
                     SETTINGS, STOP_GAPS, V1, log, read, seal, verify, write)

CODE = Path(__file__).resolve().parent
STAGES = {"extra_train": (472001, 8, (-34, 32)), "dev_4hold": (472002, 4, HOLDS)}
REQUIRED_SMOKE = ("all_lifted", "all_arrived", "all_readable", "hold_-34_both_missed",
                  "hold_-34_visible_top_y", "hold_32_both_missed", "hold_32_visible_top_y")
THRESHOLDS = dict(extra_arrived=30, extra_readable=30, physical_blocks=3, full_model_blocks=3,
                  hold_margin=.20, old_brier=.08, min_reader_distance=.50, passing_seeds=2,
                  adapter_cos=.95, adapter_mse=.08, adapter_min_distance=.50, first_pass_seats=20,
                  cell_seats=3, median_margin=.25)


def key(*items):
    return sha256(repr(("breakaway-hold-repair-v2", *items)).encode()).hexdigest()[:20]


def design(stage):
    seed, count, holds = STAGES[stage]
    rng = random.Random(seed)
    sessions = []
    for index in range(count):
        ident = key(seed, index)
        jitter = [round(rng.uniform(-bound, bound), 3) for bound in BOUNDS]
        jobs = [dict(trial_id=key(ident, setting, hold), group=key(ident, hold), side="right",
                     carry_goal_pose=GOAL, reset_jitter=jitter, lip_x_mm=32, setting=setting,
                     negative_guide_abs_mm=neg, positive_guide_abs_mm=pos, magnitude_set_mm=[24, 35],
                     grasp_offset_mm=hold)
                for (setting, (neg, pos)), hold in product(SETTINGS.items(), holds)]
        rng.shuffle(jobs)
        sessions.append(dict(session_id=ident, split=stage, jobs=jobs))
    rng.shuffle(sessions)
    return sessions


def pickup_design():
    seed = 472004
    rng = random.Random(seed)
    scenes = []
    for reset in range(4):
        jitter = [round(rng.uniform(-bound, bound), 4) for bound in (3.5, 6., 8.)]
        for (setting, guides), (condition, gap) in product(SETTINGS.items(), STOP_GAPS.items()):
            ident = key(seed, reset, setting, condition)
            order = list(COMMANDS)
            rng.shuffle(order)
            scenes.append(dict(scene_id=ident, reset=reset, setting=setting, pickup_condition=condition,
                               stop_gap_mm=gap, reset_jitter=jitter, lip_x_mm=32,
                               guide_magnitudes_mm=list(guides), order=order,
                               branches={str(hold): key(ident, hold) for hold in COMMANDS}))
    rng.shuffle(scenes)
    return dict(randomization_seed=seed, count=72, scenes=scenes)


def disjoint(plans, grid):
    existing, paths = prior(include_smoke=True)
    for stage, sessions in plans.items():
        _, n, holds = STAGES[stage]
        current = ids(sessions)
        if list(map(len, current)) != [n, n*len(holds), 32, n] or sessions != design(stage):
            raise ValueError(f"Invalid manifest for {stage}")
        existing = update_distinct(existing, current, stage)
    scenes = grid["scenes"]
    scene_ids = {job["scene_id"] for job in scenes}
    pickup = (scene_ids, scene_ids, {tid for job in scenes for tid in job["branches"].values()},
              {tuple(job["reset_jitter"]) for job in scenes})
    if list(map(len, pickup)) != [24, 24, 72, 4] or grid != pickup_design():
        raise ValueError("Invalid sealed pre-pickup scene grid")
    update_distinct(existing, pickup, "prepickup_eval")
    return paths


def evidence():
    v1 = read(V1/"results/verification.json")
    verify(V1, v1["result_sha256"])
    verify(ROOT, v1["source_sha256"])
    assert read(V1/"diagnosis/archived_diagnosis.json")["verification"]["passed"]
    checks = read(V1/"results/smoke.json")["checks"]
    if not all(checks[name] for name in REQUIRED_SMOKE):
        raise ValueError("Failed required v1 extreme-hold check")
    return v1


def precommit():
    evidence()
    frozen_inputs()
    source = read(QUALIFICATION)
    verify(ROOT, source["source_sha256"])
    prior_splits = read(KNOWN/"splits.json")
    verify(KNOWN, {"splits.json": read(KNOWN/"precommit.json")["files_sha256"]["splits.json"]})
    splits = dict(original_train=prior_splits["original_train"],
                  original_development=prior_splits["original_development"],
                  existing_24_35_train=prior_splits["new_train"])
    if [len(set(v)) for v in splits.values()] != [96, 48, 64] or len(set().union(*splits.values())) != 208:
        raise ValueError("Unexpected inherited Pool B membership")
    for tids in splits.values():
        for tid in tids:
            verify(ROOT, prior_splits["inputs_sha256"][tid])
    plans = {stage: design(stage) for stage in STAGES}
    grid = pickup_design()
    paths = disjoint(plans, grid)
    sources = paths + [QUALIFICATION, KNOWN/"splits.json", V1/"results/verification.json",
                       *sorted(CODE.glob("*.py"))]
    OUT.mkdir()
    (OUT/"results").mkdir()
    for stage, sessions in plans.items():
        folder = OUT/stage
        for name in ("logs", "audit", "scoring"):
            (folder/name).mkdir(parents=True)
        payload = dict(dataset=stage, count=32, randomization_seed=STAGES[stage][0],
                       session_order=[s["session_id"] for s in sessions],
                       capture=source["capture"], breakaway=source["breakaway"], contract=source["contract"])
        write(folder/"manifest.json", payload)
        write(folder/"groups.json", groups(sessions))
        write(folder/"audit/jobs.json", sessions)
        write(folder/"manifest.sha256.json", seal(folder, ["manifest.json", "groups.json", "audit/jobs.json"]))
        splits[stage] = [j["trial_id"] for s in sessions for j in s["jobs"]]
    write(OUT/"splits.json", splits)
    write(OUT/"prepickup_eval.json", grid)
    outputs = ["splits.json", "prepickup_eval.json", *[f"{s}/manifest.sha256.json" for s in STAGES]]
    write(OUT/"precommit.json", dict(outputs=seal(OUT, outputs),
                                    sources=seal(ROOT, [str(p.relative_to(ROOT)) for p in sources])
                                    | source["source_sha256"], thresholds=THRESHOLDS))
    log("protocol")
    print({part: len(ids) for part, ids in splits.items()}, flush=True)


def load_stage(stage):
    verify(OUT, read(OUT/"precommit.json")["outputs"])
    folder = OUT/stage
    verify(folder, read(folder/"manifest.sha256.json"))
    manifest = read(folder/"manifest.json")
    sessions = read(folder/"audit/jobs.json")
    if sessions != design(stage) or groups(sessions) != read(folder/"groups.json"):
        raise ValueError(f"Modified manifest in {stage}")
    return folder, manifest, sessions


if __name__ == "__main__":
    precommit()
