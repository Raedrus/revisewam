"""Precommit the fresh Fixture B schedule and verify historical disjointness."""
from hashlib import sha256
from itertools import product
import random

from training.breakaway_hold_repair.protocol import prior, update_distinct
from training.breakaway_hold_repair_v3.protocol import pickup_ids
from training.known_geometry_vq.protocol import ids

from .common import CODE, GOAL, KEY, OUT, ROOT, digest, protected_snapshot, read, seal, verify, write
from .diagnose_archived import ARCHIVE, COMMANDS, MODELS, SEEDS, WM, model_paths

SEED = 474001
BOUNDS = (3.5, 6., 8.)
CELLS = [("right", lip, cond, gap) for lip, (cond, gap) in
         product(("near", "far"), (("free", None), ("close", .8), ("far", 40.)))]
CELLS += [("left", lip, "free", None) for lip in ("near", "far")]
POOL = ROOT / "outputs/pool-a-v1/manifest.json"
THRESHOLDS = {"minimum_oracle": 16, "minimum_lift_and_arrive": 90, "oracle_fraction": .85,
              "maximum_brier": .15, "passing_seeds": 2}


def key(*items):
    return sha256(repr((KEY, *items)).encode()).hexdigest()[:20]


def design():
    rng = random.Random(SEED)
    scenes = []
    for reset in range(4):
        jitter = [round(rng.uniform(-b, b), 4) for b in BOUNDS]
        session = key("session", SEED, reset)
        for side, lip, cond, gap in CELLS:
            ident = key("scene", session, side, lip, cond)
            order = list(COMMANDS)
            rng.shuffle(order)
            scenes.append(dict(scene_id=ident, session_id=session, group=ident, reset=reset,
                               side=side, lip=lip, pickup_condition=cond, stop_gap_mm=gap,
                               reset_jitter=jitter, carry_goal_pose=GOAL[side], order=order,
                               branches={str(cmd): key(ident, cmd) for cmd in COMMANDS}))
    rng.shuffle(scenes)
    pool = read(POOL)
    return dict(dataset=KEY, fixture="B", randomization_seed=SEED, jitter_bounds=BOUNDS,
                commands=list(COMMANDS), seeds=list(SEEDS), count=96, scenes=scenes,
                capture=pool["capture"], breakaway=pool["breakaway"], thresholds=THRESHOLDS)


def disjoint(manifest):
    from training.breakaway_hold_repair.common import ARCHIVE as KNOWN_PICKUP, OUT as V1
    from training.breakaway_hold_repair_v3.common import OUT as V3, V2

    existing, paths = prior(include_smoke=True)
    paths = set(paths)
    for run, stages in ((V1, ("extra_train", "dev_5hold")), (V2, ("extra_train", "dev_4hold")),
                        (V3, ("smoke", "deep_train", "dev_deep"))):
        for stage in stages:
            path = run / stage / "audit/jobs.json"
            if run == V1 and not path.is_file():
                continue
            paths.add(path)
            existing = [a | b for a, b in zip(existing, ids(read(path)), strict=True)]
    for folder in (KNOWN_PICKUP, V1 / "prepickup", V2 / "prepickup", V3 / "prepickup"):
        path = folder / "manifest.json"
        if not path.exists() and folder == V1 / "prepickup":
            continue
        paths.add(path)
        existing = [a | b for a, b in zip(existing, pickup_ids(read(path)), strict=True)]
    for fx in ("B", "C"):
        path = ARCHIVE / fx / "manifest.json"
        paths.add(path)
        for job in read(path)["scenes"]:
            existing[0].update(job[k] for k in ("session_id", "scene_id", "group") if k in job)
            existing[1].add(job["group"])
            existing[2].update(job["trials"].values())
            existing[3].add(tuple(job["jitter"]))
    scenes = manifest["scenes"]
    current = (
        {s[k] for s in scenes for k in ("session_id", "scene_id")},
        {s["group"] for s in scenes},
        {tid for s in scenes for tid in s["branches"].values()},
        {tuple(s["reset_jitter"]) for s in scenes},
    )
    if list(map(len, current)) != [36, 32, 96, 4]:
        raise ValueError("Wrong unique session/scene, group, trial, or jitter counts")
    update_distinct(existing, current, KEY)
    return sorted(paths)


def verify_precommit():
    hashes = read(OUT / "precommit.sha256.json")
    if set(hashes) != {"precommit.json", "manifest.json"}:
        raise ValueError("Precommit seal does not cover manifest and precommit")
    verify(OUT, hashes)
    p = read(OUT / "precommit.json")
    verify(ROOT, p["sources"] | p["models"] | p["historical_identities"])
    if p["manifest_sha256"] != hashes["manifest.json"]:
        raise ValueError("Manifest digest differs from precommit")
    return read(OUT / "manifest.json")


def main():
    archived = OUT / "diagnosis/archived_bc.json"
    diagnostic = read(archived)
    if not diagnostic["passed"]:
        raise ValueError("Archived original reproduction failed")
    manifest = design()
    paths = disjoint(manifest)
    snapshot = OUT / "protected-before.json"
    write(snapshot, protected_snapshot())
    model_files = [WM / f"seed_{seed}/bundle.pt" for seed in SEEDS]
    model_files.extend(path for m in MODELS for s in SEEDS for path in model_paths(m, s))
    legacy = read(POOL)
    verify(ROOT, legacy["skill_sha256"] | legacy["collection_sha256"] | diagnostic["seals"])
    sources = list(CODE.glob("*.py")) + [archived, POOL, snapshot,
                                       ROOT / "training/fixture_seat_evaluation/terminal.py"]
    write(OUT / "manifest.json", manifest)
    write(OUT / "precommit.json", dict(
        sources=seal(ROOT, [p.relative_to(ROOT) for p in sorted(sources)])
        | legacy["skill_sha256"] | legacy["collection_sha256"] | read(ARCHIVE / "freeze.json"),
        models=seal(ROOT, [p.relative_to(ROOT) for p in model_files]),
        historical_identities=seal(ROOT, [p.relative_to(ROOT) for p in paths]),
        manifest_sha256=digest(OUT / "manifest.json"),
        primary="forecast weighted argmax; ties follow ascending command order",
    ))
    write(OUT / "precommit.sha256.json", seal(OUT, ("precommit.json", "manifest.json")))
    verify_precommit()
    print(f"Sealed {len(manifest['scenes'])} scenes and {manifest['count']} branches against {len(paths)} historical files.",
          flush=True)


if __name__ == "__main__":
    main()
