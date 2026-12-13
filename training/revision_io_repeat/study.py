"""Frozen near-lip right guide replication. Setup and outcome audit only."""
from pathlib import Path
import random
from unittest.mock import patch

from training.revision_clearance.panel import Panel, cli, ROOT, read, require, verify, digest, write, COMMANDS
from training.revision_forecast.study import Forecast, OUT as SOURCE, BASE
from training.revision_qualification import geometry

HERE=Path(__file__).resolve().parent
REPORT=ROOT/"reports/revision-io-repeat-20261212"
OUT=ROOT/"outputs/revision-io-repeat-20261212-v1"
ORIGINAL="1d863b74adc97940dbb3"
N=12
LOCAL=4
CELL=next(j for j in Forecast.CELLS if j["layout"]=="IO" and j["condition"]=="close")


def build_runner(engine,plan,job,out,phase):
    # The geometry builder normally logs the payload trajectory passively. Omit it here.
    with patch.object(geometry,"_passive_grasp",lambda *_:None):
        return geometry.build_runner(engine,plan,job,out,phase)


def event(j):
    return (all(e["arrived"] for e in j["outcomes"]) and
            j["status"][0]!="seated" and j["status"][1:]==["seated","failed"] and
            all(tr.get("released") is True for tr in j["traces"][1:]))


def decision(rows):
    require(sorted(j["reset"] for j in rows)==list(range(N+LOCAL)),"Incomplete resets")
    broad=sorted(j["reset"]+1 for j in rows if j["reset"]<N and event(j))
    local=sorted(j["reset"]+1-N for j in rows if j["reset"]>=N and event(j))
    return dict(broad=broad,local=local,repeatable=any(i<=N//2 for i in broad) and any(i>N//2 for i in broad))


def assess(out,rows):
    for j in rows:
        path=j["scene_id"]+".json"
        a=read(out/"interventions"/("capture-"+path))
        geometry.verify_geometry(j,a)
        require(a==read(out/"interventions"/("execute-"+path)),"Geometry drift")
    require(not list((out/"interventions").glob("grasp-*")) and
            not list((out/"interventions").glob("arrival-*")),"Unexpected pose log")
    return decision(rows)


class Repeat(Forecast):
    NAME=OUT.name
    PLAN="plans/revision-io-repeat.md"
    SEED=477301
    BLOCKS=N+LOCAL
    CELLS=[CELL]
    build_runner=staticmethod(build_runner)
    assess=staticmethod(assess)

    def schedule(self):
        plan=super().schedule()
        initial=read(SOURCE/"manifest.json")
        ref=next(j for j in initial["scenes"] if j["scene_id"]==ORIGINAL)
        rng=random.Random(477302)
        nearby=[[round(x+rng.uniform(-d,d),4) for x,d in zip(ref["reset_jitter"],(.15,.40,.40),strict=True)]
                for _ in range(LOCAL)]
        require(all(plan[k]==initial[k] for k in ("breakaway","capture","commands")),"Settings changed")
        for j in plan["scenes"]:
            require(all(j[k]==ref[k] for k in ("layout","lip","side","variant","guide_mm","lip_mm",
                "body_mm","pickup_condition","stop_gap_mm","carry_goal_pose")),"Wrong scene")
            if j["reset"]>=N:
                j["reset_jitter"]=nearby[j["reset"]-N]
        plan["nearby_seed"]=477302
        plan["broad_count"]=N
        return plan

    def extra_files(self):
        verify(SOURCE,{"closed.json":"32beaef1ab98d6eb8dce6256b54a8f9b187cf86b206d75b93ad456b773b95757"})
        verify(SOURCE,read(SOURCE/"fit.json"))
        return super().extra_files()+[HERE/"study.py",REPORT/"parent-v1.14.sha256",
            SOURCE/"manifest.json",SOURCE/"fit.json",SOURCE/"closed.json",
            ROOT/"training/revision_forecast/fit.py",ROOT/"training/revision_forecast/predict.py"]

    def runner_module(self):
        return "training.revision_io_repeat.study"

    def validate_capture(self,out,plan):
        from training.revision_forecast.predict import issue
        files=[]
        for j in plan["scenes"]:
            p=out/"interventions"/("capture-"+j["scene_id"]+".json")
            geometry.verify_geometry(j,read(p))
            files.append(p)
        write(out/"issued.json",issue(self,plan))
        return files+[out/"issued.json",SOURCE/"fit.json"]


if __name__=="__main__":
    cli(Repeat())
