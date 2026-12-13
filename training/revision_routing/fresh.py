"""Independent development starts, all predictions locked prior to execution."""
import sys
import time
from pathlib import Path
import torch
from training.revision_clearance import panel as fixed
from training.revision_clearance.replicate import Replication
from training.revision_clearance.vision import feature,STROKE_MM
from training.revision_alignment.study import Alignment
from training.revision_qualification import geometry,guide
from training.revision_qualification.old_heads import sources
from training.revision_study.contracts import COMMANDS,image
from training.world_model.dataset import PICKUP_WS_CROP_FRAC
from training.revision_discovery.diagnose import pick
from training.revision_discovery.data import OUT as DISC
from .predict import issue,load
from .fit import OUT,CODE,PLAN,ROOT,read,require,verify,digest,write


def nearest(x):
    return min(COMMANDS,key=lambda c:abs(x-c))


def corrected(codes,travel):
    missing=STROKE_MM-travel
    indices=[COMMANDS.index(nearest(c-missing)) for c in COMMANDS]
    return codes[indices],nearest(12+missing)


@torch.no_grad()
def predictions(study,plan):
    models=load()
    scores=issue(models,study,plan["scenes"])
    for j in plan["scenes"]:
        folder=study.start(j)
        travel=STROKE_MM*feature(image(folder/"start-workspace.png",PICKUP_WS_CROP_FRAC))
        nest=image(folder/"prepickup-nest-crop.png").expand(3,-1,-1,-1)
        group=scores[j["scene_id"]]
        for s,(entry,*_) in models.items():
            row=group[str(s)]
            # Same incumbent score corresponds to the same predicted grip and nest.
            raw=torch.tensor(row["cases"]["current"]["keep"]["logits"])
            logits,edge=corrected(raw,travel)
            row["edge"]=dict(travel=travel,rule=edge,
                choice=pick(logits,torch.tensor(row["transport"])),logits=logits.tolist())
            entry.assert_frozen()
    return scores


def check_right(out,rows):
    result=[]
    for j in rows:
        sid=j["scene_id"]
        folder=out/"interventions"
        require(read(folder/f"capture-{sid}.json")==read(folder/f"execute-{sid}.json"),"Geometry drift")
    for block in range(3):
        by={(j["layout"],j["variant"]):j for j in rows if j["reset"]==block}
        require(len(by)==4,"Incomplete block")
        for change in ("base","finish"):
            io,oi=by["IO",change],by["OI",change]
            result.append(dict(block=block,variant=change,matched=guide.matched(io,oi),
                opposite=io["status"]==["failed","seated","failed"] and oi["status"]==["seated","failed","failed"],
                invariant=all(by[k,change]["status"]==by[k,"base"]["status"] for k in ("IO","OI"))))
    return dict(blocks=result,passed=all(r["matched"] and r["opposite"] and r["invariant"] for r in result))


class Fresh(fixed.Panel):
    NAME="revision-routing-fresh-20261212-v1"
    SEED=476702
    PLAN="plans/revision-routing.md"
    BOUNDS=(3.5,6.,8.)
    CELLS=[cell|dict(variant=v) for cell in guide.CELLS if cell["side"]=="right" for v in ("base","finish")]
    build_runner=staticmethod(geometry.build_runner)
    assess=staticmethod(check_right)

    def extra_files(self):
        require(digest(PLAN)==digest(OUT/"goal.md"),"Changed goal")
        verify(OUT,read(OUT/"selection.json"))
        verify(OUT,read(OUT/"fit.json"))
        paths=[*sources(),*sorted(CODE.glob("*.py")),*sorted((ROOT/"training/revision_discovery").glob("*.py")),
               ROOT/"training/revision_clearance/vision.py",OUT/"fit.json",OUT/"selection.json",
               *[OUT/key for key in read(OUT/"fit.json")],OUT/"recommendations.json",
               DISC/"fit.json",*[DISC/f"seed-{s}/refit/models.pt" for s in range(3)]]
        for old in (fixed.Panel(),Replication(),Alignment()):
            verify(old.out,read(old.out/"precommit.sha256.json"))
            paths.append(old.out/"manifest.json")
        return paths

    def runner_module(self):
        return "training.revision_routing.fresh"

    def validate_capture(self,out,plan):
        if self.NAME==Fresh.NAME:
            paths=[]
            for job in plan["scenes"]:
                p=out/"interventions"/f"capture-{job['scene_id']}.json"
                geometry.verify_geometry(job,read(p))
                paths.append(p)
        else:
            paths=fixed.validate_capture(out,plan)
        dest=out/"routing.json"
        write(dest,predictions(self,plan))
        return [*paths,dest]

    def phase(self,step):
        if step=="execute":
            proof=read(self.out/"routing-readback.json")
            require(proof["digest"]==digest(self.out/"routing.json"),"Missing routing readback")
        super().phase(step)
        if step=="replay":
            require(read(self.out/"routing.json")==predictions(self,self.plan()),"New choices drifted")
            write(self.out/"routing-readback.json",dict(digest=digest(self.out/"routing.json"),ns=time.time_ns()))


class Transfer(Fresh):
    NAME="revision-routing-transfer-20261212-v1"
    SEED=476703
    PLAN="plans/revision-routing-transfer.md"
    CELLS=Replication.CELLS
    BOUNDS=(.12,.60,.40)
    build_runner=staticmethod(fixed.build_runner)
    assess=staticmethod(fixed.assess)

    def extra_files(self):
        return super().extra_files()+[Fresh().out/"manifest.json"]

    def schedule(self):
        plan=super().schedule()
        plan["jitter_center"]=[-3.32,-4.48,-4.68]
        for j in plan["scenes"]:
            j["reset_jitter"]=[round(v+t,4) for v,t in zip(j["reset_jitter"],plan["jitter_center"],strict=True)]
        return plan


if __name__=="__main__":
    # Workers inherit the cohort through the launch environment.
    import os
    fixed.cli({"fresh":Fresh,"transfer":Transfer}[os.environ["ROUTING_COHORT"]]())
