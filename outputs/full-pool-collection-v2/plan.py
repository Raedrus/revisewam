"""Freeze randomized reset sessions and the v2 model/audit boundary."""
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent.parent
PILOT = ROOT / "outputs/mini-pilot-v2"
OUT = ROOT / "outputs"
GOALS = {"left": [.340, -.115, 0.0], "right": [.340, .115, 0.0]}
STOPS = {"free": None, "stop_close": .8, "stop_far": 40.}
COMMANDS = (-12, 12, 32)
HOLD_RECIPES = (-32, -12, 12, 32)
QUAL_GRID = ((-12, 35), (8, 35), (16, 35), (24, 35), (32, 35),
             (8, 24), (8, 27), (8, 30), (8, 33))
SEEDS = {"qualification": 307145241, "a": 318476317, "b": 319682137}
DIRS = {"qualification": "fixture-a-adjustable-qualification-v1",
        "a": "pool-a-v1", "b": "pool-b-fixture-a-v1"}
SOURCES = ("manifest.json", "plan.py", "collect.py", "review.py", "verify.py",
           "verification.json", "grip_ranking_check/report.json", "grip_ranking_check/run_check.py")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(*args):
    return hashlib.sha256(repr(args).encode()).hexdigest()[:20]


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def new_plan(mode, geometries=None):
    pilot = read(PILOT / "manifest.json")
    sealed = (PILOT / "manifest.sha256").read_text().split()[0]
    assert digest(PILOT / "manifest.json") == sealed
    frozen = pilot["skill_sha256"]
    for path, expected in frozen.items():
        assert digest(ROOT / path) == expected, path
    rng = random.Random(SEEDS[mode])
    is_rack = mode != "a"
    plans = []
    if mode == "qualification":
        sessions = [(side, "qualification", 0) for side in GOALS]
        geometries = QUAL_GRID
    elif mode == "a":
        sessions = [(None, "development" if index in (2, 7) else "train", index) for index in range(10)]
    else:
        assert geometries and len(set(map(tuple, geometries))) in (6, 7, 8)
        assert all(tuple(g) in QUAL_GRID for g in geometries)
        sessions = [(side, "development" if index == 1 else "train", index)
                    for side in GOALS for index in range(3)]
    rng.shuffle(sessions)

    def jitter():
        bounds = (1., 1.5, 2.5) if is_rack else (3.5, 6., 8.)
        return [round(rng.uniform(-bound, bound), 3) for bound in bounds]

    for side, split, index in sessions:
        session = key(mode, SEEDS[mode], side, index)
        jobs = []
        if is_rack:
            for prep in HOLD_RECIPES:
                reset = jitter()
                group = key(session, prep)
                for lip, guide in geometries:
                    jobs.append(dict(trial_id=key(group, lip, guide), group=group, side=side,
                                     carry_goal_pose=GOALS[side], reset_jitter=reset,
                                     lip_x_mm=lip, guide_abs_x_mm=guide, grasp_offset_mm=prep))
        else:
            for side, grasp in itertools.product(GOALS, COMMANDS):
                reset = jitter()
                group = key(session, side, grasp)
                for condition, gap in STOPS.items():
                    jobs.append(dict(trial_id=key(group, condition), group=group, side=side,
                                     carry_goal_pose=GOALS[side], reset_jitter=reset, grasp_offset_mm=grasp,
                                     stop_condition=condition, stop_gap_mm=gap))
        rng.shuffle(jobs)
        plans.append(dict(session_id=session, split=split, jobs=jobs))

    groups = {"train": [], "development": [], "qualification": []}
    for session in plans:
        groups[session["split"]].append(dict(session_id=session["session_id"],
                                            groups=sorted({job["group"] for job in session["jobs"]}),
                                            trial_ids=[job["trial_id"] for job in session["jobs"]]))
    plan_code = {str(p.relative_to(ROOT)): digest(p) for p in sorted(CODE.glob("*.py"))
                 if p.name not in ("review_labels.py",)}
    manifest = dict(schema_version="mini-pilot-v2", dataset=DIRS[mode], collection_mode=mode,
                    count=sum(len(s["jobs"]) for s in plans), session_count=len(plans),
                    session_order=[s["session_id"] for s in plans],
                    randomization_seed=SEEDS[mode],
                    skill_sha256=frozen, collection_sha256=plan_code,
                    pilot_sha256={s: digest(PILOT / s) for s in SOURCES},
                    capture=dict(pilot["capture"], startup_physics_ticks=6), breakaway=pilot["breakaway"],
                    contract=pilot["contract"]["pool_b_rack" if is_rack else "pool_a_tray"],
                    model_feature_exclusions=["trial_id", "matched_hold_group", "session_group", "audit", "scoring"],
                    private_channels={"bookkeeping": "audit/", "settled_rgb": "scoring/"},
                    outcome_rubric=pilot["outcome_rubric"])
    if mode in ("a", "b"):
        diagnostic = OUT / "fixture-a-first-reset-qualification-v2" / "startup-verification.json"
        assert read(diagnostic)["passed"]
        manifest["startup_verification_sha256"] = digest(diagnostic)
    if mode == "b":
        result = OUT / DIRS["qualification"] / "qualification.json"
        manifest["qualification_sha256"] = digest(result)
        manifest["production_geometry_rule"] = read(result)["production_geometry_rule"]
    folder = OUT / DIRS[mode]
    folder.mkdir()
    (folder / "audit").mkdir()
    (folder / "logs").mkdir()
    if is_rack:
        (folder / "scoring").mkdir()
    write(folder / "groups.json", groups)
    write(folder / "audit" / "jobs.json", plans)
    write(folder / "manifest.json", manifest)
    (folder / "manifest.sha256").write_text(
        "".join(f"{digest(folder / artifact)}  {artifact}\n"
                for artifact in ("manifest.json", "groups.json", "audit/jobs.json")))
    return folder


if __name__ == "__main__":
    for mode in sys.argv[1:]:
        geometries = None
        if mode == "b":
            geometries = read(OUT / DIRS["qualification"] / "qualification.json")["production_geometries"]
        print(new_plan(mode, geometries))
