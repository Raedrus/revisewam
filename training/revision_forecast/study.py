"""Fresh matched free and stopped pickups. Model scores are sealed before motion."""
from pathlib import Path
from training.revision_clearance.panel import Panel, cli, ROOT, read, require, verify, digest, write, COMMANDS
from training.revision_grip.study import Grip, build_runner, check_layout
from training.revision_sliding.study import BASE
from training.revision_qualification import guide

HERE=Path(__file__).resolve().parent
REPORT=ROOT/"reports/revision-forecast-20261212"
OUT=ROOT/"outputs/revision-forecast-20261212-v1"
PLAN=ROOT/"plans/revision-forecast.md"


def contrasts(rows):
    blocks=[]
    for i in range(3):
        group=[j for j in rows if j["reset"]==i]
        require(len(group)==5 and len({tuple(j["reset_jitter"]) for j in group})==1,"Unmatched starts")
        wins={}
        for j in group:
            w=[c for c,v in zip(COMMANDS,j["status"],strict=True) if v=="seated"]
            wins[j["layout"]+"_"+j["pickup_condition"]]=w[0] if len(w)==1 else None
        def switch(a,b):
            return wins[a] is not None and wins[b] is not None and wins[a]!=wins[b]
        blocks.append(dict(reset=i,sole=wins,distinct=len(set(wins.values())-{None})>=2,
                           stops=[k for k in ("IO","OI") if switch(k+"_free",k+"_close")],
                           guides=[k for k in ("free","close") if switch("IO_"+k,"OI_"+k)]))
    return dict(blocks=blocks,passed=blocks[-1]["distinct"] and sum(b["distinct"] for b in blocks)>=2)


def assess(out,rows):
    for j in rows:
        d=out/"interventions"
        name=j["scene_id"]+".json"
        parts=read(d/("layout-capture-"+name))
        check_layout(j,parts)
        require(parts==read(d/("layout-execute-"+name)),"Layout changed")
        if j["side"]=="right":
            for c in COMMANDS:
                guide.movement(out,j,c)
    return contrasts(rows)


class Forecast(Panel):
    NAME=OUT.name
    PLAN=str(PLAN.relative_to(ROOT))
    SEED=477201
    BOUNDS=(2.,3.,4.)
    CELLS=[Grip.CELLS[0]]+[j|dict(condition=k) for j in guide.CELLS if j["side"]=="right"
                           for k in ("free","close")]
    build_runner=staticmethod(build_runner)
    assess=staticmethod(assess)

    def schedule(self):
        plan=super().schedule()
        for j in plan["scenes"]:
            if j.pop("condition","free")=="close":
                j.update(pickup_condition="close",stop_gap_mm=.8)
        return plan

    def extra_files(self):
        verify(BASE,read(BASE/"fit.json"))
        old=set()
        for path in (ROOT/"outputs").glob("revision-*/manifest.json"):
            m=read(path)
            for j in m.get("scenes",[])+[a for jobs in m.get("stages",{}).values() for a in jobs]:
                if "reset_jitter" in j:
                    old.add(tuple(j["reset_jitter"]))
        require(not any(tuple(j["reset_jitter"]) in old for j in self.schedule()["scenes"]),"Old reset")
        return [HERE/"study.py",REPORT/"parent-v1.13.sha256",BASE/"fit.json",
                ROOT/"training/revision_grip/study.py",ROOT/"training/revision_sliding/sensors.py",
                ROOT/"training/revision_sliding/audit.py",ROOT/"training/revision_placement/fit.py",
                ROOT/"outputs/mini-pilot-v2/held_offset.py",ROOT/"outputs/mini-pilot-v2/breakaway.py",
                *[BASE/p/"manifest.json" for p in ("qualify","train","development")]]

    def runner_module(self):
        return "training.revision_forecast.study"

    def validate_capture(self,out,plan):
        from .predict import issue
        files=[]
        for j in plan["scenes"]:
            p=out/"interventions"/f"layout-capture-{j['scene_id']}.json"
            check_layout(j,read(p))
            files.append(p)
        write(out/"issued.json",issue(self,plan))
        return files+[out/"issued.json",out/"fit.json",HERE/"predict.py",HERE/"fit.py"]

    def phase(self,step):
        if step=="execute":
            proof=read(self.out/"replayed.json")
            require(proof["hash"]==digest(self.out/"issued.json"),"Missing sensor replay")
        super().phase(step)
        if step in ("replay","audit"):
            from .predict import issue
            scores=issue(self,self.plan())
            require(scores==read(self.out/"issued.json"),"Changed forecast")
            original=self.choices(self.plan())[1]["scenes"]
            require(all(r["panel"]==original[k]["seeds"] for k,r in scores.items()),"Legacy drift")
            if step=="replay":
                write(self.out/"replayed.json",dict(hash=digest(self.out/"issued.json"),exact=True))


if __name__=="__main__":
    cli(Forecast())
