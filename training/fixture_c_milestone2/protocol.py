"""Precommit Fixture C's acquisition splits and repeatability gates."""
from hashlib import sha256
from pathlib import Path
import random

from training.breakaway_hold_repair.protocol import prior
from training.fixture_b_zeroshot.common import ENV, GOAL, PYTHON, seal
from training.fixture_b_zeroshot.diagnose_archived import (
    ARCHIVE, COMMANDS, MODELS, ROOT, SEEDS, WM, digest, model_paths, read, verify, verify_archives, write,
)

CODE = Path(__file__).resolve().parent
KEY = "fixture-c-milestone2-v1"
OUT = ROOT / "outputs" / KEY
B = ROOT / "outputs/fixture-b-zeroshot-v1"
A = ROOT / "outputs/breakaway-hold-repair-v3"
ARCHIVED_C = ARCHIVE / "C/manifest.json"
SPLITS = {"confirmation": (475001, 6), "adaptation_train": (475002, 4),
          "adaptation_dev": (475003, 2), "locked_test": (475004, 6)}
CONDITIONS = (("free", None), ("close", .8), ("far", 40.))
BOUNDS = (3.5, 6., 8.)
GATES = {
    "physical": {"min_lift_and_arrive": 51, "min_oracle_scenes": 12},
    "repeatability": {"condition": "close", "seated_command_mm": 12, "missed_command_mm": 32,
                      "min_resets_per_seed": 2, "min_seeds": 2, "both_commands_must_lift_and_arrive": True},
    "arrival_diagnostic": {"method": "Replace only G's grip forecast with R's observed grip. "
                           "Keep forecast transport probabilities and the same nest crop.",
                           "supports_vq_first_when": "The target error repeats after substitution at the same "
                           "seed/reset pairs for at least two resets per seed in at least two seeds."},
    "later_revision": {"locked_target_corrections_per_seed": 2, "min_seeds": 2,
                       "max_losses_on_frozen_seated_scenes_per_seed": 0,
                       "retention": "Check paired first-pass seats for every seed on the sealed 24-scene A "
                       "and 32-scene B reference cohorts with their published scoring contracts. Require zero "
                       "losses on frozen seated scenes. Report Brier and AUROC separately.",
                       "constant_control": "Report comparison to +12 mm. A claim of command selection benefit "
                       "requires a first-pass improvement over that control on held-out C."},
}


def key(*values):
    return sha256(repr((KEY, *values)).encode()).hexdigest()[:20]


def design():
    archive = read(ARCHIVED_C)
    splits = {}
    for name, (seed, count) in SPLITS.items():
        rng = random.Random(seed)
        scenes = []
        for block in range(count):
            session = key(name, block)
            jitter = [round(rng.uniform(-bound, bound), 4) for bound in BOUNDS]
            for condition, gap in CONDITIONS:
                ident = key(session, condition)
                order = list(COMMANDS)
                rng.shuffle(order)
                scenes.append(dict(scene_id=ident, session_id=session, group=ident, reset=block,
                                   side="right", lip="near", pickup_condition=condition, stop_gap_mm=gap,
                                   reset_jitter=jitter, carry_goal_pose=GOAL["right"], order=order,
                                   branches={str(c): key(ident, c) for c in COMMANDS}))
        rng.shuffle(scenes)
        splits[name] = dict(seed=seed, reset_blocks=count, scenes=scenes, branch_count=3 * len(scenes))
    return dict(dataset=KEY, fixture="C", fixture_c_paper=archive["fixture_c_paper"],
                capture=archive["capture"], breakaway=archive["breakaway"],
                splits=splits, gates=GATES, seeds=SEEDS, commands=COMMANDS,
                scored_this_run="confirmation", primary="pre-pickup weighted argmax, ties toward lower command",
                purpose="Fresh zero-shot baseline and repeatability check. Reserve all other splits.")


def identities(jobs):
    return [
        {j[k] for j in jobs for k in ("session_id", "scene_id")},
        {j["group"] for j in jobs},
        {tid for job in jobs for tid in job["branches"].values()},
        {tuple(j["reset_jitter"]) for j in jobs},
    ]


def disjoint(manifest):
    existing, paths = prior(include_smoke=True)
    paths = set(paths)
    prior_commit = read(B / "precommit.json")
    verify(ROOT, prior_commit["historical_identities"])
    paths.update(ROOT / p for p in prior_commit["historical_identities"])
    paths.add(B / "manifest.json")

    def collect(node):
        if isinstance(node, list):
            for entry in node:
                collect(entry)
        if not isinstance(node, dict):
            return
        for field in ("scene_id", "session_id"):
            if field in node:
                existing[0].add(node[field])
        if "group" in node:
            existing[0].add(node["group"])
            existing[1].add(node["group"])
        if "trial_id" in node:
            existing[2].add(node["trial_id"])
        for field in ("trials", "branches"):
            if field in node and isinstance(node[field], dict):
                existing[2].update(tid for tid in node[field].values() if isinstance(tid, str))
        for field in ("reset_jitter", "jitter"):
            if field in node:
                existing[3].add(tuple(node[field]))
        for value in node.values():
            collect(value)

    for path in paths:
        collect(read(path))
    for name, split in manifest["splits"].items():
        jobs, blocks = split["scenes"], split["reset_blocks"]
        ids = identities(jobs)
        if list(map(len, ids)) != [4 * blocks, 3 * blocks, 9 * blocks, blocks]:
            raise ValueError(f"Wrong split counts for {name}")
        for axis, old, curr in zip(("session/scene", "group", "trial", "jitter"), existing, ids, strict=True):
            if overlap := old & curr:
                raise ValueError(f"Repeated {axis} in {name}: {overlap}")
            old.update(curr)
    return sorted(paths)


def verify_precommit():
    hashes = read(OUT / "precommit.sha256.json")
    if set(hashes) != {"manifest.json", "precommit.json"}:
        raise ValueError("Missing manifest or precommit digest")
    verify(OUT, hashes)
    pre = read(OUT / "precommit.json")
    verify(ROOT, pre["inputs_sha256"])
    if pre["manifest_sha256"] != hashes["manifest.json"]:
        raise ValueError("Manifest SHA-256 differs from precommit")
    return read(OUT / "manifest.json")


def precommit():
    if not read(B / "results/fixture_b.json")["routing"]["passed"]:
        raise ValueError("Fixture B routing gate did not pass")
    verify(B, read(B / "precommit.sha256.json"))
    verify(B, read(B / "decisions.sha256.json"))
    archive_seals = verify_archives()
    manifest = design()
    history = disjoint(manifest)
    frozen_models = [WM / f"seed_{s}/bundle.pt" for s in SEEDS]
    frozen_models += [p for method in MODELS for seed in SEEDS for p in model_paths(method, seed)]
    inputs = [
        *CODE.glob("*.py"), *(ROOT / "training/fixture_b_zeroshot").glob("*.py"),
        ROOT / "training/fixture_seat_evaluation/terminal.py",
        ROOT / "DEVELOPMENT.md",
        A / "prepickup/manifest.json", A / "prepickup/decisions.sha256.json", A / "results/prepickup.json",
        B / "precommit.sha256.json", B / "decisions.sha256.json", B / "results/fixture_b.json",
        *history, *frozen_models,
    ]
    files = seal(ROOT, [p.relative_to(ROOT) for p in sorted(set(inputs))])
    files.update(archive_seals)
    files.update(read(ARCHIVE / "freeze.json"))
    write(OUT / "manifest.json", manifest)
    write(OUT / "precommit.json", dict(inputs_sha256=files, manifest_sha256=digest(OUT / "manifest.json"),
                                     history=[str(p.relative_to(ROOT)) for p in history],
                                     model_files=[str(p.relative_to(ROOT)) for p in frozen_models]))
    write(OUT / "precommit.sha256.json", seal(OUT, ("manifest.json", "precommit.json")))
    verify_precommit()
    print(f"Sealed {len(history)} historical sources and splits "
          + str({k: len(v["scenes"]) for k, v in manifest["splits"].items()}), flush=True)


def confirmation(manifest):
    return manifest["splits"]["confirmation"]["scenes"]
