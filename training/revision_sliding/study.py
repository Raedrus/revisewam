"""Three independent cohorts using the existing matched sliding execution bank."""
import os
from pathlib import Path
from training.revision_clearance.panel import Panel, cli, ROOT, read, require, verify, digest, write, COMMANDS
from training.revision_grip.study import Grip, build_runner, check_layout
from training.revision_placement.transfer import Matched

HERE=Path(__file__).resolve().parent
REPORT=ROOT/"reports/revision-sliding-20261212"
BASE=ROOT/"outputs/revision-sliding-20261212-v1"
PHASES={"qualify":(477101,6),"train":(477102,12),"development":(477103,6)}


def support(rows):
    winners=[j["reset"] for j in rows if j["status"]==["seated","failed","failed"]
             and all(t["arrived"] for t in j["outcomes"])]
    return dict(qualifying=sorted(winners),passed=len(winners)>=2 and max(winners)>=len(rows)//2)


def assess(out,rows):
    for j in rows:
        folder=out/"interventions"
        parts=read(folder/f"layout-capture-{j['scene_id']}.json")
        check_layout(j,parts)
        require(parts==read(folder/f"layout-execute-{j['scene_id']}.json"),"Geometry drift")
    return support(rows)


class Sliding(Panel):
    PLAN="plans/revision-sliding.md"
    CELLS=Grip.CELLS[:1]
    BOUNDS=(2.,3.,4.)
    build_runner=staticmethod(build_runner)
    assess=staticmethod(assess)

    def __init__(self,phase):
        self.stage=phase
        self.SEED,self.BLOCKS=PHASES[phase]
        self.NAME=f"revision-sliding-20261212-v1/{phase}"
        super().__init__()

    def runner_module(self):
        return "training.revision_sliding.study"

    def extra_files(self):
        old=Matched().out
        verify(old,{"closed.json":"8626233b493ed984af31d9bcc4667d1bd53cceb88cb8122af7a0ea8b2422a510"})
        files=[HERE/"study.py",HERE/"sensors.py",REPORT/"parent-v1.12.sha256",
               ROOT/"training/revision_grip/study.py",ROOT/"training/revision_placement/fit.py",
               ROOT/"training/revision_discovery/models.py",ROOT/"plans/revision-placement-fit.md",
               old/"closed.json",ROOT/"outputs/mini-pilot-v2/held_offset.py",
               ROOT/"outputs/mini-pilot-v2/breakaway.py"]
        known=set()
        for path in (ROOT/"outputs").glob("revision-*/manifest.json"):
            m=read(path)
            for j in m.get("scenes",[])+[a for jobs in m.get("stages",{}).values() for a in jobs]:
                if "reset_jitter" in j:
                    known.add(tuple(j["reset_jitter"]))
        require(all(tuple(j["reset_jitter"]) not in known for j in self.schedule()["scenes"]),"Old reset")
        if self.stage!="qualify":
            q=BASE/"qualify"
            verify(q,read(q/"evaluated.sha256.json"))
            require(read(q/"closed.json")["gate"]["passed"],"Qualification failed")
            files.extend([q/"manifest.json",q/"closed.json"])
        if self.stage=="development":
            verify(BASE,read(BASE/"fit.json"))
            files.extend([BASE/"train/manifest.json",BASE/"fit.json",HERE/"fit.py",HERE/"evaluate.py"])
        return files

    def validate_capture(self,out,plan):
        from .sensors import issue
        files=[]
        for j in plan["scenes"]:
            path=out/"interventions"/f"layout-capture-{j['scene_id']}.json"
            check_layout(j,read(path))
            files.append(path)
        write(out/"sensor-decisions.json",issue(self,plan))
        return files+[out/"sensor-decisions.json"]

    def phase(self,step):
        if step=="plan":
            BASE.mkdir(exist_ok=True)
        if step in ("replay","audit","execute"):
            from .sensors import issue
            plan=self.plan()
            bank=read(self.out/"sensor-decisions.json")
            require(bank==issue(self,plan),"Sensor replay mismatch")
            prior=self.choices(plan)[1]["scenes"]
            require(all(r["panel"]==prior[k]["seeds"] for k,r in bank.items()),"Non-public dependency")
        super().phase(step)


if __name__=="__main__":
    cli(Sliding(os.environ["SLIDING_PHASE"]))
