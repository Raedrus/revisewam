"""Diagnostic consistency of separately trained state, fingertip and gap predictions.

No postprocessing of predictions used by the registered planner or scoring arms.
"""
import torch
from training.world_model.models_v2 import ActionDynamics,PandaFK
from .cohorts import locked,receipt,path
from .contracts import REPORT,load,digest
from .effects import ARCHIVE
from .fit import restore
from .study import STUDY,data_for
from .rollout import transitions,predict


@torch.no_grad()
def consistency(d,model):
    fk=PandaFK().to(d.x.device)
    pred=predict(model,d)
    tip=torch.cat([fk(q)[0] for q in pred["q"].split(2048)])
    gap=pred["q"][:,-2:].sum(-1)
    def compare(a,b):
        return dict(tip_mm=float(1000*(a-d.tip).norm(dim=-1).mean()),gap_mm=float(1000*(b-d.gap).abs().mean()))
    return dict(measured_steps=len(d),direct=compare(pred["tip"],pred["gap"]),kinematic=compare(tip,gap),
           internal_tip_disagreement_mm=float(1000*(tip-pred["tip"]).norm(dim=-1).mean()),
           internal_gap_disagreement_mm=float(1000*(gap-pred["gap"]).abs().mean()))


def run():
    cfg=load(ARCHIVE)
    rows=locked("archive")["rows"]
    torch.set_num_threads(1)
    results={}
    for j in range(3):
        _,examples,_=data_for(rows,"A_valid" if j<2 else "B_old_valid")
        d=transitions(examples,j)
        for seed in cfg["train"]["seeds"]:
            for mode in ("step","blind"):
                p=STUDY/str(seed)/(mode+str(j)+".pt")
                model=restore(p,ActionDynamics(j).cuda())
                results[f"{seed}/{mode}{j}"]=dict(checkpoint=digest(p),**consistency(d,model))
    receipt(REPORT/"kinematic-consistency.json",dict(archive=digest(path("archive")),
             diagnostic_only=True,results=results))


if __name__=="__main__":
    run()
