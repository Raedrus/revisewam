"""Direct matched check on the deployed slide. No tuning or new fitting."""
from training.revision_clearance.panel import Panel, cli
from training.revision_grip.study import Grip, check_layout, arrival, verdict
from .collect import CODE, OUT, read, require, verify


def assess(out, rows):
    blocks = []
    for j in sorted(rows,key=lambda r:r["reset"]):
        folder=out/"interventions"
        sid=j["scene_id"]
        parts=read(folder/f"layout-capture-{sid}.json")
        check_layout(j,parts)
        require(parts==read(folder/f"layout-execute-{sid}.json"),"Layout changed")
        for tid in j["branches"].values():
            arrival(out,tid)
        wins=[c for c,t in zip((-12,12,32),j["status"],strict=True) if t=="seated"]
        complete=all(e["arrived"] for e in j["outcomes"])
        wrong=[int(s) for s,z in j["observed"].items() if z["logits"][1]>z["logits"][0]
               and z["weighted"][1]>z["weighted"][0]]
        blocks.append(dict(reset=j["reset"],wins=wins,wrong=wrong,guides=False,
            informative=complete and wins==[-12] and j["status"][1]=="failed"))
    result=verdict(blocks)
    del result["guide_reversals"]
    return result


class Matched(Grip):
    NAME="revision-placement-slide-20261212-v1"
    PLAN="plans/revision-placement-transfer.md"
    SEED=477004
    BOUNDS=(2.,3.,4.)
    CELLS=Grip.CELLS[:1]
    assess=staticmethod(assess)

    def schedule(self):
        plan=Panel.schedule(self)
        direct=read(OUT/"manifest.json")
        require(all(plan[k]==direct[k] for k in ("breakaway","capture")),"Different capture")
        starts={j["reset"]:j for j in direct["stages"]["development"] if j["fixture"]=="B"}
        for j in plan["scenes"]:
            parent=starts[j["reset"]]
            require(all(parent[k]==j[k] for k in ("side","lip","stop_gap_mm","pickup_condition","carry_goal_pose")),
                    "Wrong scene")
            j["reset_jitter"]=parent["reset_jitter"]
            j["matched_scene"]=parent["scene_id"]
        return plan

    def extra_files(self):
        verify(OUT,read(OUT/"score-lock.json"))
        verify(OUT,read(OUT/"fit.json"))
        return super().extra_files()+[CODE/"transfer.py",CODE/"collect.py",CODE/"score.py",CODE/"fit.py",
            OUT/"lock.json",OUT/"score-lock.json",OUT/"development/closed.json"]

    def runner_module(self):
        return "training.revision_placement.transfer"


if __name__=="__main__":
    cli(Matched())
