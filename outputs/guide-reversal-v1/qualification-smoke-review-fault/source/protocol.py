"""Frozen scene designs, public schema and private split bookkeeping."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import shlex

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/guide-reversal-v1"
ORIGINAL = ROOT / "outputs/pool-b-fixture-a-v1"
MODEL = ROOT / "outputs/wm-full-v1"
LEGACY = ROOT / "outputs/full-pool-collection-v2"
PILOT = ROOT / "outputs/mini-pilot-v2"
PYTHON = "/home/rae/miniconda3/envs/lab/bin/python"
GOAL = [0.340, 0.115, 0.0]
HOLDS = (-12, 12)
LIPS = (32, 24)
BOUNDS = (1.0, 1.5, 2.5)
SEEDS = dict(smoke=421700, qualification=421701, confirmation=421702,
             train=421703, development=421704, locked=421705)
COUNTS = dict(smoke=16, qualification=32, confirmation=16, train=128, development=32, locked=32)
COMPARISONS = (("OO", "IO"), ("OO", "OI"), ("IO", "II"), ("OI", "II"), ("IO", "OI"))


def geometry(inner, outer):
    return {"OO": (outer, outer), "IO": (inner, outer),
            "OI": (outer, inner), "II": (inner, inner)}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def seal(path, names):
    return {name: digest(path / name) for name in names}


def verify(path, hashes):
    for name, expected in hashes.items():
        if digest(path / name) != expected:
            raise ValueError(f"Hash mismatch: {path / name}")


def oid(*items):
    return hashlib.sha256(repr(("guide-reversal-v1", *items)).encode()).hexdigest()[:20]


def stage_root(stage, out=OUT):
    if stage == "smoke":
        return out / "qualification/smoke"
    if stage in ("train", "development", "locked"):
        return out / "practice" / stage
    return out / stage


def design(stage, selection=None):
    rng = random.Random(SEEDS[stage])
    if stage in ("smoke", "qualification"):
        settings = [geometry(24, 35)]
        configs = [(LIPS, settings)] * 2 if stage == "qualification" else [((32,), settings)] * 4
    elif stage == "confirmation":
        settings = [{key: geometry(24, 35)[key] for key in selection["comparison"]}]
        configs = [((selection["lip_x_mm"],), settings)] * 4
    else:
        magnitude_sets = {"train": ((24, 35), (26, 33)), "development": ((25, 34),),
                          "locked": ((27, 32),)}
        settings = [geometry(*pair) for pair in magnitude_sets[stage]]
        configs = [((selection["lip_x_mm"],), settings)] * (8 if stage == "train" else 4)
    holds = HOLDS if stage != "smoke" else (-12,)
    sessions = []
    for block, (lips, settings) in enumerate(configs):
        session = oid(stage, SEEDS[stage], block)
        jitter = [round(rng.uniform(-bound, bound), 3) for bound in BOUNDS]
        jobs = []
        cells = [
            (name, negative, positive, sorted({value for pair in grid.values() for value in pair}))
            for grid in settings for name, (negative, positive) in grid.items()
        ]
        for lip, (name, negative, positive, magnitudes), hold in itertools.product(lips, cells, holds):
            jobs.append(dict(trial_id=oid(session, lip, name, negative, positive, hold),
                             group=oid(session, hold), side="right", carry_goal_pose=GOAL,
                             reset_jitter=jitter, lip_x_mm=lip, setting=name,
                             negative_guide_abs_mm=negative, positive_guide_abs_mm=positive,
                             magnitude_set_mm=magnitudes,
                             grasp_offset_mm=hold))
            if stage == "smoke":
                jobs[-1]["symmetric_reference"] = block >= 2 and name in ("OO", "II")
        # Each reference matches the order and scene commands of the corresponding new adapter process.
        if stage == "smoke" and block >= 2:
            for job in jobs:
                job["reset_jitter"] = sessions[block - 2]["jobs"][0]["reset_jitter"]
        if stage != "smoke":
            rng.shuffle(jobs)
        sessions.append(dict(session_id=session, split=stage, jobs=jobs))
    if stage != "smoke":
        rng.shuffle(sessions)
    return sessions


def groups(sessions):
    split = sessions[0]["split"]
    return {split: [dict(session_id=session["session_id"],
                         groups=sorted({job["group"] for job in session["jobs"]}),
                         trial_ids=[job["trial_id"] for job in session["jobs"]])
                    for session in sessions]}


def identities(sessions):
    return (
        {s["session_id"] for s in sessions},
        {j["group"] for s in sessions for j in s["jobs"]},
        {j["trial_id"] for s in sessions for j in s["jobs"]},
        {tuple(j["reset_jitter"]) for s in sessions for j in s["jobs"]},
    )


def check_disjoint(*collections):
    for left, right in itertools.combinations(map(identities, collections), 2):
        if any(a & b for a, b in zip(left, right, strict=True)):
            raise ValueError("Overlapping session, hold group, trial or reset jitter")


def check_design(stage, sessions, selection=None):
    if sessions != design(stage, selection):
        raise ValueError(f"{stage} differs from its frozen design or execution order")
    jobs = [job for session in sessions for job in session["jobs"]]
    session_ids, _, ids, jitters = identities(sessions)
    if len(ids) != len(jobs) or len(jobs) != COUNTS[stage] or len(session_ids) != len(sessions):
        raise ValueError(f"Invalid counts or identities in {stage}")
    if len(jitters) != (2 if stage == "smoke" else len(sessions)) or any(
        len({tuple(j["reset_jitter"]) for j in s["jobs"]}) != 1 for s in sessions
    ):
        raise ValueError(f"Reset jitter must be identical within a block and fresh across blocks in {stage}")


def check_practice_geometry(collections, original, lip):
    def tuples(sessions, original_symmetric=False):
        return {
            (lip, j["guide_abs_x_mm"], j["guide_abs_x_mm"]) if original_symmetric
            else (lip, j["negative_guide_abs_mm"], j["positive_guide_abs_mm"])
            for s in sessions for j in s["jobs"] if j["lip_x_mm"] == lip
        }

    train = tuples(collections["train"]) | tuples([s for s in original if s["split"] == "train"], True)
    development = tuples(collections["development"])
    locked = tuples(collections["locked"])
    if train & development or train & locked or development & locked:
        raise ValueError("Exact held-out geometry overlaps a training or held-out split")


def frozen_inputs():
    original = read(ORIGINAL / "manifest.json")
    verify(ROOT, original["skill_sha256"] | original["collection_sha256"])
    verify(PILOT, original["pilot_sha256"])
    anchors = {
        "manifest.json": None, "groups.json": None, "audit/jobs.json": None,
    }
    for line in (ORIGINAL / "manifest.sha256").read_text().splitlines():
        checksum, name = line.split()
        anchors[name] = checksum
    verify(ORIGINAL, anchors)
    verification = read(ORIGINAL / "verification.json")
    if verification["attempts"] != original["count"]:
        raise ValueError("Original Pool B verification count differs from manifest")
    checkpoints = read(MODEL / "checkpoint_verification.json")
    if [row["seed"] for row in checkpoints] != [0, 1, 2]:
        raise ValueError("Unexpected original checkpoint seeds")
    verify(MODEL, {f"seed_{row['seed']}/bundle.pt": row["sha256"] for row in checkpoints})
    return original


def precommit(stages, selection=None, out=OUT):
    if any(stage in ("train", "development", "locked") for stage in stages):
        if set(stages) != {"train", "development", "locked"}:
            raise ValueError("Precommit all practice splits together")
        confirmation = read(out / "results/confirmation.json")
        if not confirmation["passed"] or confirmation["selection"] != selection:
            raise ValueError("Practice requires a passed confirmation")
        if not (out / "results/confirmation-baseline.json").is_file():
            raise ValueError("Record all original frozen baselines before practice")
    if "confirmation" in stages and read(out / "results/qualification.json")["selection"] != selection:
        raise ValueError("Confirmation must match the published qualification decision")
    if ("confirmation" in stages or "train" in stages) and not selection:
        raise ValueError("A frozen selected contrast is required")
    original = frozen_inputs()
    old_sessions = read(ORIGINAL / "audit/jobs.json")
    new = {stage: design(stage, selection) for stage in stages}
    prior = [read(stage_root(stage, out) / "audit/jobs.json") for stage in SEEDS
             if stage not in stages and (stage_root(stage, out) / "manifest.sha256.json").is_file()]
    check_disjoint(old_sessions, *prior, *new.values())
    if "train" in new:
        check_practice_geometry(new, old_sessions, selection["lip_x_mm"])
    rel = lambda path: str(path.relative_to(ROOT))
    references = original["skill_sha256"] | original["collection_sha256"]
    references |= {rel(PILOT / name): checksum for name, checksum in original["pilot_sha256"].items()}
    code = Path(__file__).resolve().parent
    references |= {rel(path): digest(path) for path in (
        ROOT / "plans/fixture-guide-reversal.md", ORIGINAL / "manifest.json",
        ORIGINAL / "groups.json", ORIGINAL / "verification.json", ORIGINAL / "audit/jobs.json",
        MODEL / "checkpoint_verification.json", code / "protocol.py", code / "adapter.py",
        code / "collector.py", code / "observations.py", code / "ranking.py", code / "smoke.py",
        ROOT / "training/world_model/dataset.py", ROOT / "training/world_model/eval_transfer.py",
        ROOT / "training/world_model/models.py", ROOT / "training/world_model/train.py",
    )}
    for stage, sessions in new.items():
        check_design(stage, sessions, selection)
        folder = stage_root(stage, out)
        (folder / "audit").mkdir(parents=True)
        (folder / "logs").mkdir()
        if stage != "smoke":
            (folder / "scoring").mkdir()
        manifest = dict(schema_version="guide-reversal-v1", dataset=stage,
                        count=COUNTS[stage], session_count=len(sessions), selection=selection,
                        session_order=[session["session_id"] for session in sessions],
                        randomization_seed=SEEDS[stage], skill_sha256=original["skill_sha256"],
                        source_sha256=references, capture=original["capture"],
                        breakaway=original["breakaway"], contract=original["contract"],
                        outcome_rubric=original["outcome_rubric"])
        files = {"manifest.json": manifest, "groups.json": groups(sessions), "audit/jobs.json": sessions}
        for name, data in files.items():
            write(folder / name, data)
        write(folder / "manifest.sha256.json", seal(folder, files))


def load_stage(folder, *, sources=False):
    verify(folder, read(folder / "manifest.sha256.json"))
    manifest = read(folder / "manifest.json")
    sessions = read(folder / "audit/jobs.json")
    check_design(manifest["dataset"], sessions, manifest["selection"])
    if read(folder / "groups.json") != groups(sessions):
        raise ValueError("Published group membership differs from manifest jobs")
    if sources:
        verify(ROOT, manifest["source_sha256"])
    return manifest, sessions


def record_command(out, argv):
    results = out / "results"
    results.mkdir(parents=True, exist_ok=True)
    with (results / "commands.log").open("a") as stream:
        stream.write(shlex.join(argv) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("initial", "confirmation", "practice"))
    args = parser.parse_args()
    if args.phase == "initial":
        precommit(("smoke", "qualification"))
    else:
        selection = read(OUT / "results/qualification.json")["selection"]
        precommit(("confirmation",) if args.phase == "confirmation"
                  else ("train", "development", "locked"), selection)


if __name__ == "__main__":
    import sys
    record_command(OUT, [PYTHON, "-m", "training.guide_reversal.protocol", *sys.argv[1:]])
    main()
