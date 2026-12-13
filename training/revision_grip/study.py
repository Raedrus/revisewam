"""Matched grip investigation. No motor or model update."""
from pathlib import Path
import time

import torch

from training.revision_clearance.panel import (Panel, ROOT, require, read, write, verify, digest, cli, COMMANDS)
from training.revision_qualification import geometry, guide
from training.revision_alignment.study import Alignment, arrival
from training.revision_routing.fresh import Fresh, Transfer
from training.revision_encoders import features as enc

HERE = Path(__file__).resolve().parent
REPORT = ROOT/"reports/revision-grip-20261212"
CENTER = (2.8063,4.0374,-4.9536)


def build_runner(engine,plan,job,out,phase):
    # Use the original left Fixture B, with no adjustment to its screws or guide blocks.
    if job["side"]=="left":
        runner = engine.FixtureBRunner(plan,job)
    else:
        runner = geometry.build_runner(engine,plan,job,out,phase)
    from pxr import Usd,UsdGeom
    stage = runner.scene.sim.get_initial_stage()
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_],useExtentsHint=False)
    parts = {}
    for name in ("Body","Seat","LipPost","LipLedge","GuideNearL","GuideNearR","GuideFarL","GuideFarR"):
        prim = stage.GetPrimAtPath("/World/Fixture/"+name)
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        parts[name] = [list(box.GetMin()),list(box.GetMax())]
    for i in range(2):
        for j in range(2):
            label = f"Fastener{i}{j}"
            parts[label] = list(stage.GetPrimAtPath("/World/Fixture/"+label).GetAttribute("xformOp:translate").Get())
    check_layout(job,parts)
    folder = out/"interventions"
    sid = job["scene_id"]
    if phase=="execute":
        require(parts==read(folder/f"layout-capture-{sid}.json"),"Geometry changed")
    write(folder/f"layout-{phase}-{sid}.json",parts)
    if phase=="capture":
        return runner
    original = runner.observe
    count = 0
    def observe():
        nonlocal count
        rgb,q = original()
        branch,frame = divmod(count,4)
        count += 1
        if frame==2:
            tid = job["branches"][str(job["order"][branch])]
            pose = runner.scene.payload.data.root_link_state_w[0,:7].detach().cpu().tolist()
            write(folder/f"arrival-{tid}.json",dict(trial=tid,pose=pose,tick=int(runner.scene.step_index),
                                                    joints=q.tolist(),use="evaluation_only"))
        return rgb,q
    runner.observe = observe
    return runner


def check_layout(job,parts):
    def center(name):
        return (sum(p[0] for p in parts[name])/2-.340)*1000
    require(abs(center("LipPost")-job["lip_mm"])<.01 and abs(center("LipLedge")-job["lip_mm"])<.01,
            "Lip drift")
    for i in range(2):
        for j in range(2):
            require(abs(parts[f"Fastener{i}{j}"][0]-(.34+(-1,1)[i]*.063))<1e-6,"Fastener drift")
        for flank in ("L","R"):
            key = ("GuideFar","GuideNear")[i]+flank
            require(abs(center(key)-(-1,1)[i]*job["guide_mm"][i])<.01,"Guide drift")


def verdict(blocks):
    require([v["reset"] for v in blocks]==[0,1,2],"Incomplete blocks")
    def repeat(flags):
        return sum(flags)>=2 and flags[-1]
    supported = repeat([b["informative"] for b in blocks])
    seeds = [s for s in range(3) if repeat([b["informative"] and s in b["wrong"] for b in blocks])]
    return dict(supported=supported,recurring_seeds=seeds,repeated=len(seeds)>=2,
                guide_reversals=sum(b["guides"] for b in blocks),blocks=blocks)


def assess(out,rows):
    blocks = []
    for i in range(3):
        d = {j["layout"]:j for j in rows if j["reset"]==i}
        require(len(d)==4 and len({tuple(r["reset_jitter"]) for r in d.values()})==1,"Unmatched block")
        for j in d.values():
            sid = j["scene_id"]
            parts = read(out/"interventions"/f"layout-capture-{sid}.json")
            check_layout(j,parts)
            require(parts==read(out/"interventions"/f"layout-execute-{sid}.json"),"Geometry drift")
            for tid in j["branches"].values():
                arrival(out,tid)
        wins = {k:[c for c,status in zip(COMMANDS,j["status"],strict=True) if status=="seated"]
                for k,j in d.items()}
        complete = all(x["arrived"] for k in ("near","far") for x in d[k]["outcomes"])
        wrong = [int(s) for s,z in d["near"]["observed"].items()
                 if z["logits"][1]>z["logits"][0] and z["weighted"][1]>z["weighted"][0]]
        informative = complete and wins["near"]==[-12] and d["near"]["status"][1]=="failed"
        blocks.append(dict(reset=i,informative=informative,wrong=wrong,wins=wins,
                           guides=wins["IO"]==[12] and wins["OI"]==[-12]))
    return verdict(blocks)


class Grip(Panel):
    NAME = "revision-grip-20261212-v1"
    PLAN = "plans/revision-grip.md"
    SEED = 476901
    BOUNDS = (.15,.40,.40)
    CELLS = [dict(side="left",lip=k,layout=k,variant="base",body_mm=142,lip_mm=x,guide_mm=[38,38])
             for k,x in (("near",12),("far",-12))]+[j for j in guide.CELLS if j["side"]=="right"]
    build_runner = staticmethod(build_runner)
    assess = staticmethod(assess)

    def schedule(self):
        plan = super().schedule()
        plan["center"] = list(CENTER)
        for j in plan["scenes"]:
            j["reset_jitter"] = [round(a+b,4) for a,b in zip(CENTER,j["reset_jitter"],strict=True)]
        return plan

    def extra_files(self):
        enc.check_parents()
        verify(enc.OUT,read(enc.OUT/"fit.json"))
        verify(enc.REPO,read(enc.OUT/"protocol.json")["repo"])
        require(digest(enc.CKPT)==enc.SHA,"DINO changed")
        return [HERE/"study.py",HERE/"forecast.py",REPORT/"parent-v1.10.sha256",
                *sorted(enc.HERE.glob("*.py")),*sorted((ROOT/"training/revision_internals").glob("*.py")),
                *sorted((ROOT/"training/revision_alignment").glob("*.py")),
                *[s.out/"manifest.json" for s in (Alignment(),Fresh(),Transfer())],
                enc.OUT/"fit.json",enc.OUT/"train.pt",*enc.OUT.glob("*-dino_early.pt"),enc.OUT/"protocol.json"]

    def runner_module(self):
        return "training.revision_grip.study"

    def validate_capture(self,out,plan):
        from .forecast import issue
        files = []
        for j in plan["scenes"]:
            p = out/"interventions"/f"layout-capture-{j['scene_id']}.json"
            check_layout(j,read(p))
            files.append(p)
        dest = out/"extra.json"
        write(dest,issue(self,plan))
        return files+[dest]

    def phase(self,step):
        if step=="execute":
            require(read(self.out/"extra-replay.json")["digest"]==digest(self.out/"extra.json"),"No replay")
        super().phase(step)
        if step=="replay":
            from .forecast import issue
            require(read(self.out/"extra.json")==issue(self,self.plan()),"Changed predictions")
            write(self.out/"extra-replay.json",dict(digest=digest(self.out/"extra.json"),ns=time.time_ns()))


if __name__=="__main__":
    cli(Grip())
