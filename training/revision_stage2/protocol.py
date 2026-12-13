"""Immutable precommit, split isolation and decision checks for fresh development."""
import hashlib
import json
import random
from pathlib import Path

from training.fixture_b_zeroshot.common import GOAL, START_FILES, seal
from training.fixture_b_zeroshot.protocol import BOUNDS, POOL
from training.fixture_c_milestone2.protocol import disjoint, identities
from training.revision_study.contracts import COMMANDS
from training.revision_study.receipts import digest, write, verify

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
NAME = "revision-study-stage2-dev-20261212-v1"
OUT = ROOT / "outputs" / NAME
PILOT = ROOT / "outputs/revision-study-pilot-20261212-v1"
PILOT_HASH = "80c6ab9a722a4737f0be612c96c1d95c0671484bc5bfe2b10e8547d02fafac75"
MASTER = ROOT / "REVISEWAM_ARCHITECTURE_MASTER.md"
SEED = 476201
CELLS = [(side, lip, cond, gap) for lip in ("near", "far") for side,cond,gap in
         (("left", "free", None), ("right", "free", None), ("right", "close", .8))]


def read(path):
    return json.loads(path.read_bytes())


def key(*args):
    return hashlib.sha256(repr((NAME, *args)).encode()).hexdigest()[:20]


def design():
    rng = random.Random(SEED)
    pool = read(POOL)
    jobs = []
    for block in range(3):
        session = key("block", block)
        jitter = [round(rng.uniform(-b, b), 4) for b in BOUNDS]
        for side, lip, cond, gap in CELLS:
            ident = key(session, side, lip, cond)
            order = list(COMMANDS)
            rng.shuffle(order)
            jobs.append(dict(scene_id=ident, session_id=session, group=ident, reset=block,
                             side=side, lip=lip, pickup_condition=cond, stop_gap_mm=gap,
                             reset_jitter=jitter, carry_goal_pose=GOAL[side], order=order,
                             branches={str(c): key(ident, c) for c in COMMANDS}))
    rng.shuffle(jobs)
    return dict(dataset=NAME, split="development", fixture="B", scenes=jobs, count=54, reset_blocks=3,
                commands=list(COMMANDS), seeds=[0,1,2], randomization_seed=SEED, jitter_bounds=list(BOUNDS),
                capture=pool["capture"], breakaway=pool["breakaway"])


def check_history(manifest):
    # Compare only identity manifests, including every reserved C block.
    c = ROOT / "outputs/fixture-c-milestone2-v1"
    verify(c, read(c / "precommit.sha256.json"))
    historical = read(c / "manifest.json")
    paths = disjoint(historical) + [c / "manifest.json"]
    # Each half has three cells per block, as required by the historical identity checker.
    for side in (0, 1):
        jobs = [j for j in manifest["scenes"] if (j["lip"] == "far") == bool(side)]
        disjoint({"splits":{"fresh":{"reset_blocks":3, "scenes":jobs}}})
    current = identities(manifest["scenes"])
    if list(map(len, current)) != [21,18,54,3]:
        raise ValueError("Unexpected reset or identity overlap")
    for split in historical["splits"].values():
        if any(a & b for a,b in zip(current, identities(split["scenes"]), strict=True)):
            raise ValueError("Reserved or historical C identity reused")
    return paths


def precommit():
    manifest = design()
    paths = check_history(manifest)
    if digest(PILOT / "complete.json") != PILOT_HASH:
        raise ValueError("Wrong pilot")
    verify(PILOT, read(PILOT / "complete.json")["files"])
    verify(ROOT, read(PILOT / "sources.json"))
    pool = read(POOL)
    verify(ROOT, pool["skill_sha256"] | pool["collection_sha256"])
    sources = [CODE / f for f in ("__init__.py","protocol.py","acquire.py")]
    sources += [POOL, ROOT / "plans/revision-stage2.md", ROOT / "sim/assets/panda.usd",
                ROOT / "training/fixture_seat_evaluation/terminal.py",
                ROOT / "training/breakaway_hold_repair_v2/arrival_depth.py",
                *sorted((ROOT/"training/fixture_b_zeroshot").glob("*.py")),
                ROOT/"training/fixture_c_milestone2/protocol.py", *paths]
    hashes = seal(ROOT, [p.relative_to(ROOT) for p in sources]) | pool["skill_sha256"] | pool["collection_sha256"]
    OUT.mkdir(exist_ok=False)
    (OUT / "logs").mkdir()
    from training.revision_study.receipts import publish
    publish(OUT / "master-v1.1.md", MASTER.read_bytes())
    write(OUT / "manifest.json", manifest)
    write(OUT / "precommit.json", dict(sources=hashes, history_count=len(paths), pilot=PILOT_HASH,
          architecture=digest(MASTER), budget=dict(starts=18, executions=54, blocks=3),
          scope="Stage 2 development only", fixed_students=["structured","direct","direct_aux","incumbent"],
          primary="weighted", ties=list(COMMANDS), evaluation="post-withdrawal PhysX, 45 ticks"))
    write(OUT / "precommit.sha256.json", seal(OUT, ["manifest.json","precommit.json"]))
    return verify_plan()


def verify_plan():
    hashes = read(OUT / "precommit.sha256.json")
    if set(hashes) != {"manifest.json","precommit.json"}:
        raise ValueError("Missing protocol seal")
    verify(OUT, hashes)
    plan = read(OUT / "precommit.json")
    verify(ROOT, plan["sources"])
    verify(OUT, {"master-v1.1.md":plan["architecture"]})
    manifest = read(OUT / "manifest.json")
    if manifest != design():
        raise ValueError("Schedule changed")
    return manifest


def verify_start(job):
    folder = OUT / "starts" / job["scene_id"]
    receipt = read(folder / "receipt.json")
    if set(receipt) != set(START_FILES):
        raise ValueError("Incomplete start")
    verify(folder, receipt)
    return folder


def decision_members(manifest):
    return ["lock.json", "decisions-issued.json", "decisions.json", "precommit.sha256.json",
            *[f"starts/{j['scene_id']}/receipt.json" for j in manifest["scenes"]],
            *[f"audit/capture-geometry/{j['scene_id']}.json" for j in manifest["scenes"]]]


def verified_choices(manifest):
    path = OUT / "decisions.sha256.json"
    hashes = read(path)
    if set(hashes) != set(decision_members(manifest)):
        raise ValueError("Incorrect decision seal membership")
    verify(OUT, hashes)
    lock = read(OUT / "lock.json")
    verify(ROOT, lock["files"])
    if lock["precommit"] != digest(OUT/"precommit.sha256.json"):
        raise ValueError("Protocol mismatch")
    choices = read(OUT / "decisions.json")
    if set(choices["scenes"]) != {j["scene_id"] for j in manifest["scenes"]}:
        raise ValueError("Decision population mismatch")
    for job in manifest["scenes"]:
        verify_start(job)
    return digest(path), choices
