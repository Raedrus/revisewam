import torch
from torch import nn
import pytest
from training.revision_v2.bundle import load_core,publish_core,scores,mean_decision
from training.revision_v2.controls import WidthControl,DirectQ,DirectGrip,SimpleBank,shuffle_target
from training.revision_v2.memory import Support,EpisodicMemoryBank
from training.revision_v2.actors import SkillActor
from training.revision_v2.targets import weights_digest
from training.revision_v2.fit import freeze
from training.revision_v2.forecast import prior_digest
from training.revision_v2.planner import common_candidates
from training.revision_v2.contracts import DEST
from training.world_model.models_v2 import (FactoredScorer,FixtureEncoderV2,BaseWorldModelV2,
          ExpandableGripReader,ForecastBank)


def test_portable_decision(tmp_path):
    torch.manual_seed(200)
    actors=[SkillActor(j) for j in range(3)]
    with torch.no_grad():
        for a in actors:
            a.event.weight.zero_()
            a.event.bias.zero_()
            a.event.bias[::3]=5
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
    inputs=dict(x=torch.zeros(83),key=key,frame=torch.tensor([.468,-.105,1.,0.]),
                pooled=torch.zeros(768),nest=torch.zeros(3,128,128))
    panel=common_candidates(3,18)
    expected=scores(freeze(nn.ModuleDict(m)),banks,inputs,panel,10)[0]
    publish_core(tmp_path,m,banks,dict(actor="test",order=list(m),allowed=["z"]))
    loaded,bank,_=load_core(tmp_path,"cpu")
    actual=scores(loaded,bank,inputs,panel,10)[0]
    assert mean_decision([expected])==mean_decision([actual])
    with (tmp_path/"core.pt").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError):
        load_core(tmp_path,"cpu")


def test_width_ignores_raw_evidence_after_reader_and_shuffle_respects_pairs():
    model=WidthControl(ExpandableGripReader())
    c=torch.rand(8,4)
    assert torch.equal(model.expand(c)[:,:4],c)
    labels=dict(arrival=torch.arange(64).reshape(8,8),lift=torch.arange(64).reshape(8,8)+7,
        okA=torch.ones(8,dtype=torch.bool),okL=torch.ones(8,dtype=torch.bool))
    shuffled=shuffle_target(labels,[i//2 for i in range(8)],[[0,13]]*8,970)
    assert torch.equal(shuffled["arrival"][:,:4],labels["arrival"][:,:4])
    assert (shuffled["arrival"][:,4:]!=labels["arrival"][:,4:]).all()
    assert (shuffled["lift"]-shuffled["arrival"]==7).all()
    assert (shuffled["arrival"][1::2,4:]-shuffled["arrival"][::2,4:]==8).all()
