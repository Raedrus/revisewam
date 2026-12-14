"""Engineering-only planning sandbox. Random weights, no simulated action, output never scored."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from torch import nn
from training.world_model.models_v2 import (FactoredScorer,FixtureEncoderV2,BaseWorldModelV2,
             ExpandableGripReader,ForecastBank)
from training.revision_v2.bundle import publish_core
from training.revision_v2.controls import DirectGrip,SimpleBank,DirectQ
from training.revision_v2.actors import SkillActor
from training.revision_v2.targets import weights_digest
from training.revision_v2.forecast import prior_digest
from training.revision_v2.memory import Support,EpisodicMemoryBank
from training.revision_v2.contracts import OUT,DEST
from training.revision_v2.registry import scheduled
from training.revision_v2.start_audit import start_only
from training.revision_v2.choice import PlanBroker


def main():
    torch.manual_seed(112)
    torch.set_num_threads(1)
    actors=[SkillActor(j) for j in range(3)]
    with torch.no_grad():
        for a in actors:
            a.event.weight.zero_()
            a.event.bias.zero_()
            a.event.bias[::3]=3
    m=dict(base=BaseWorldModelV2(*actors[:2]),score=FactoredScorer(actors[2]),
           simple=SimpleBank(3),reader=ExpandableGripReader(),fixture=FixtureEncoderV2(),
           direct=DirectGrip(),direct_q=DirectQ(),forecast=ForecastBank())
    key=torch.randn(12288,dtype=torch.float64)
    key/=key.norm()
    m["simple"].keys.copy_(key)
    m["simple"].commands.zero_()
    m["simple"].values.fill_(.03)
    reader=weights_digest(m["reader"])
    banks={}
    for k in ("forecast","direct"):
        if k=="forecast":
            h=prior_digest(m[k].branches[0])
        else:
            q=m[k]
            h=weights_digest(nn.ModuleList([q.embedding,q.block.f,q.block.lift,q.block.carry,
                                         q.block.codes,q.block.visual_units]))
        r=Support("A_fit","a","s",1,key,torch.tensor(DEST),torch.tensor([0.,1.]),torch.zeros(2,4),
                  torch.ones(2,dtype=torch.bool),reader,h,"z",frozenset(["old"]))
        banks[k]=[EpisodicMemoryBank([r],reader_sha=reader,prior_sha=h,permitted=["z"],visual_scale=.15,action_scale=.45)]
    f=next(x for x in scheduled() if x["role"]=="demo_fit")
    start=start_only(OUT/"slots"/f["slot"])
    with TemporaryDirectory() as temp:
        folder=Path(temp)
        publish_core(folder/"0",m,banks,dict(actor="synthetic",order=list(m),allowed=["z"]))
        planner=PlanBroker(folder,[0],2)
        try:
            a=planner.choose(start)
            b=planner.choose(start)
            assert a["decisions"]==b["decisions"]
            assert set(a["decisions"])=={"core","direct","empty","mean","direct_q","retrieval",
                                       "constant_0","constant_1","constant_2"}
            print("Read-isolated replay with random weights. No task outcomes.")
        finally:
            planner.close()


if __name__=="__main__":
    main()
