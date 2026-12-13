"""Intentional paired reuse of §21.23 conditions. No reuse of trial IDs."""
from pathlib import Path

from training.fixture_b_zeroshot.common import seal
from training.revision_clearance.panel import base, cli, ROOT, read, require, verify, digest, write, publish, COMMANDS
from training.revision_io_repeat.study import Repeat, CELL, Forecast
from training.revision_io_step90.study import OUT as ORIGINAL, assess as check_geometry

HERE = Path(__file__).resolve().parent
REPORT = ROOT / "reports/revision-blueprint-20261213"
OUT = ROOT / "outputs/revision-blueprint-20261213-v1"
MASTER = ROOT / "outputs/revision-study-baseline-20261212/REVISEWAM_ARCHITECTURE_MASTER.md"
SOURCES = (2, 4, 6, 10, 11, 12, 13, 14, 17, 21, 24)


def compare(reference, rows):
    require(set(reference) == set(SOURCES) and len(rows) == 2*len(SOURCES), "Wrong repeat cohort")
    blocks = []
    for k, source in enumerate(SOURCES):
        prior = reference[source]
        group = sorted((j for j in rows if j["reset"] == k), key=lambda j:j["replica"])
        require([j["replica"] for j in group] == [1,2] and prior in ([12],[32]), "Bad pair")
        sets = [[c for c,s in zip(COMMANDS,j["status"],strict=True) if s=="seated"] for j in group]
        blocks.append(dict(source=source, original=prior[0], repeats=sets,
                           stable=sets == [prior,prior], agree=sets[0]==sets[1]))
    n = {str(c):sum(b["stable"] for b in blocks if b["original"]==c) for c in (12,32)}
    require(sum(b["original"]==12 for b in blocks)==4, "Bad reference labels")
    return dict(blocks=blocks, stable=n, passed=n["12"]>=3 and n["32"]>=5)


def assess(out, rows):
    check_geometry(out,rows)
    old = read(ORIGINAL/"results/summary.json")["starts"]
    ref = {j["reset"]+1:j["seated"] for j in old if len(j["seated"])==1}
    return compare(ref,rows)


class Stability(Repeat):
    NAME = OUT.name
    PLAN = "plans/revision-blueprint.md"
    SEED = 477501
    BLOCKS = len(SOURCES)
    CELLS = [CELL | dict(replica=r) for r in (1,2)]
    assess = staticmethod(assess)

    def runner_module(self):
        return "training.revision_blueprint.repeat"

    def schedule(self):
        plan = Forecast.schedule(self)
        previous = read(ORIGINAL/"manifest.json")
        ref = {j["reset"]+1:j for j in previous["scenes"]}
        require(all(plan[k]==previous[k] for k in ("commands","capture","breakaway")), "Control drift")
        keys = ("layout","lip","side","variant","guide_mm","lip_mm","body_mm",
                "pickup_condition","stop_gap_mm","carry_goal_pose")
        for j in plan["scenes"]:
            orig = ref[SOURCES[j["reset"]]]
            require(all(j[k]==orig[k] for k in keys), "Mismatch with original prescription")
            j["reset_jitter"] = orig["reset_jitter"]
            j["repeat"] = True
        return plan

    def precommit(self):
        # This study requires the original offsets. Keep the parent's source locks
        # and check identity disjointness separately from deliberate reset overlap.
        verify(ORIGINAL, read(ORIGINAL/"precommit.sha256.json"))
        verify(ORIGINAL, {"evaluated.sha256.json":"f79833dd38e44606fa8d46d391ff95deb0922639dbf8f952f1451a54c16b359e"})
        verify(ORIGINAL, read(ORIGINAL/"evaluated.sha256.json"))
        verify(ROOT, {str(MASTER.relative_to(ROOT)):"73b9cc996e9071e84ff8f9a0051b09515caf1d00f0fce76747c86b959ac81609"})
        previous = read(ORIGINAL/"precommit.json")
        verify(ROOT, previous["sources"])
        plan = self.schedule()
        ids, offsets = base.identities(plan)
        require(len(ids)==4*22+11 and len(offsets)==11, "Duplicate IDs or conditions")
        paths = list((ROOT/"outputs").glob("revision-*/manifest.json"))
        for path in paths:
            old, jitter = base.identities(read(path))
            require(not ids.intersection(old), "Reused identity")
            if path.parent != ORIGINAL:
                require(not offsets.intersection(jitter), "Unrelated preparation reused")
        files = [HERE/"repeat.py", ROOT/self.PLAN, MASTER, REPORT/"parent-v1.18.sha256",
                 ORIGINAL/"results/summary.json", ORIGINAL/"closed.json", ORIGINAL/"precommit.sha256.json",
                 ORIGINAL/"evaluated.sha256.json", *paths]
        sources = previous["sources"] | seal(ROOT, sorted(p.relative_to(ROOT) for p in files))
        OUT.mkdir(exist_ok=False)
        (OUT/"logs").mkdir()
        publish(OUT/"master.md", base.MASTER.read_bytes())
        write(OUT/"manifest.json",plan)
        write(OUT/"precommit.json",dict(sources=sources, architecture=digest(base.MASTER),
              budget=dict(starts=22, executions=66, blocks=11), original_resets=list(SOURCES),
              scope="paired repeatability only", plan=self.PLAN))
        write(OUT/"precommit.sha256.json",seal(OUT,["manifest.json","precommit.json"]))
        return self.plan()


if __name__ == "__main__":
    cli(Stability())
