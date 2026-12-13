"""Versioned acquisition plans. No historical decisions or outcomes enter the design."""
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import random

from training.fixture_b_zeroshot.common import GOAL, START_FILES, seal
from training.fixture_b_zeroshot.protocol import BOUNDS, POOL
from training.revision_stage2.protocol import ROOT, PILOT, PILOT_HASH, decision_members
from training.revision_study.contracts import COMMANDS
from training.revision_study.receipts import digest, publish, verify, write

CODE = Path(__file__).resolve().parent
S2 = ROOT / "outputs/revision-study-stage2-dev-20261212-v1"
PARENT = "1734f23166a8c675ac943635234b5fb942b763ab6d90ffbf43367edd5337b5d3"
MASTER = ROOT / "REVISEWAM_ARCHITECTURE_MASTER.md"


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def key(*args):
    return sha256(repr(args).encode()).hexdigest()[:20]


def design(config):
    rng = random.Random(config.SEED)
    pool = read(POOL)
    jobs = []
    for block in range(config.BLOCKS):
        session = key(config.NAME, block)
        jitter = [round(rng.uniform(-b, b), 4) for b in BOUNDS]
        for i, cell in enumerate(config.CELLS):
            ident = key(session, i)
            order = list(COMMANDS)
            rng.shuffle(order)
            jobs.append(dict(scene_id=ident, session_id=session, group=ident, reset=block,
                             repeat=block == config.BLOCKS-1, pickup_condition="free", stop_gap_mm=None,
                             reset_jitter=jitter, carry_goal_pose=GOAL[cell["side"]], order=order,
                             branches={str(c): key(ident, c) for c in COMMANDS}, **cell))
    rng.shuffle(jobs)
    return dict(dataset=config.NAME, split="development", fixture="B", scenes=jobs,
                count=len(jobs)*3, reset_blocks=config.BLOCKS, commands=list(COMMANDS), seeds=[0,1,2],
                randomization_seed=config.SEED, jitter_bounds=list(BOUNDS),
                capture=pool["capture"], breakaway=pool["breakaway"])


def identities(obj):
    ids, jitter = set(), set()
    def visit(node):
        if isinstance(node, list):
            for v in node:
                visit(v)
        elif isinstance(node, dict):
            for k,v in node.items():
                if k in ("trial_id","scene_id","session_id","group") and isinstance(v,str):
                    ids.add(v)
                if k in ("trials","branches") and isinstance(v,dict):
                    ids.update(x for x in v.values() if isinstance(x,str))
                if k in ("reset_jitter","jitter") and isinstance(v,list) and len(v)==3:
                    jitter.add(tuple(v))
                visit(v)
    visit(obj)
    return ids, jitter


def check_history(manifest, paths):
    ids, offsets = identities(manifest)
    n, b = len(manifest["scenes"]), manifest["reset_blocks"]
    require(len(ids)==4*n+b and len(offsets)==b, "Duplicate identity or jitter")
    for path in paths:
        old, prior = identities(read(path))
        require(not (old & ids or prior & offsets), f"Non-disjoint with {path}")


class Study:
    def __init__(self, name):
        require(name in ("coverage","guide","nuisance"), "Unknown protocol")
        self.name = name
        self.config = import_module(f"{__package__}.{name}")
        self.out = ROOT / "outputs" / self.config.NAME

    def precommit(self):
        verify(S2, {"precommit.sha256.json":PARENT})
        verify(S2, read(S2/"precommit.sha256.json"))
        prior = read(S2/"precommit.json")["sources"]
        verify(ROOT, prior)
        verify(PILOT, {"complete.json":PILOT_HASH})
        verify(PILOT, read(PILOT/"complete.json")["files"])
        verify(ROOT, read(PILOT/"sources.json"))
        paths = [ROOT/p for p in prior if p.endswith(".json")] + [S2/"manifest.json"]
        extra = []
        if self.name != "coverage":
            extra = self.config.parent_files()
            paths.extend(p for p in extra if p.name=="manifest.json")
        manifest = design(self.config)
        check_history(manifest, paths)
        sources = [CODE/f for f in ("__init__.py","protocol.py","acquire.py","record.py",self.name+".py")]
        sources += sorted((ROOT/"training/revision_stage2").glob("*.py"))
        sources += [*paths, *extra, ROOT/self.config.PLAN, S2/"precommit.sha256.json"]
        hashes = prior | seal(ROOT, [p.relative_to(ROOT) for p in sources])
        self.out.mkdir(exist_ok=False)
        (self.out/"logs").mkdir()
        publish(self.out/"master.md", MASTER.read_bytes())
        write(self.out/"manifest.json", manifest)
        write(self.out/"precommit.json", dict(sources=hashes, history_count=len(paths), pilot=PILOT_HASH,
              architecture=digest(MASTER), budget=dict(starts=len(manifest["scenes"]),
              executions=manifest["count"], blocks=self.config.BLOCKS), plan=self.config.PLAN,
              fixed=["structured","direct","direct_aux","incumbent"], evaluation="post-withdrawal PhysX, 45 ticks"))
        write(self.out/"precommit.sha256.json", seal(self.out, ["manifest.json","precommit.json"]))
        return self.plan()

    def plan(self):
        hashes = read(self.out/"precommit.sha256.json")
        require(set(hashes)=={"manifest.json","precommit.json"}, "Missing parent")
        verify(self.out, hashes)
        plan = read(self.out/"precommit.json")
        verify(ROOT,plan["sources"])
        verify(self.out,{"master.md":plan["architecture"]})
        manifest = read(self.out/"manifest.json")
        require(manifest==design(self.config), "Schedule mismatch")
        return manifest

    def start(self, job):
        folder = self.out/"starts"/job["scene_id"]
        receipt = read(folder/"receipt.json")
        require(set(receipt)==set(START_FILES), "Incomplete start")
        verify(folder,receipt)
        return folder

    def choices(self, manifest):
        path = self.out/"decisions.sha256.json"
        hashes = read(path)
        require(set(hashes)==set(decision_members(manifest)), "Incorrect decision membership")
        verify(self.out,hashes)
        lock = read(self.out/"lock.json")
        verify(ROOT,lock["files"])
        require(lock["precommit"]==digest(self.out/"precommit.sha256.json"), "Invalid lock")
        result = read(self.out/"decisions.json")
        require(set(result["scenes"])=={j["scene_id"] for j in manifest["scenes"]}, "Missing scores")
        for job in manifest["scenes"]:
            self.start(job)
        return digest(path),result
