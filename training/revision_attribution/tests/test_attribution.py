import inspect
from types import SimpleNamespace
import pytest
import torch
from training.revision_attribution.protocol import schedule,COMMANDS
from training.revision_attribution.results import classify,robust,specific
from training.revision_attribution.decision import predict
from training.revision_attribution.sensors import substitute
from training.revision_study.decide import rank


def test_assignment():
    spec=schedule()
    assert spec==schedule()
    assert len({x["trial"] for j in spec["scenes"] for x in j["jobs"]})==spec["count"]==144
    for b in range(4):
        cells=[j for j in spec["scenes"] if j["block"]==b]
        assert len({tuple(j["reset_jitter"]) for j in cells})==1
        assert {(j["support"],j["stop_gap_mm"]) for j in cells}=={
            (s,g) for s in ("flat2","raised") for g in (4,16)}
        for j in cells:
            assert (j["side"],j["layout"],j["guide_mm"])==("right","IO",[24,35])
            assert {x["mode"] for x in j["jobs"]}=={"shared"}
            for k in ("rep","position"):
                assert {(x["command"],x[k]) for x in j["jobs"]}=={(c,i) for c in COMMANDS for i in range(3)}


def test_fixed_winner_only():
    hit={-12:1,12:3,32:0}
    assert classify(hit,32,[12]*3)["corrected"]
    for a in ([12,12,-12],[12,None,12],[32]*3):
        assert classify(hit,32,a)==dict(missed=True,corrected=False,repair=None)
    for v in ({12:2},{32:1},{12:0,-12:0}):
        assert not classify(hit|v,32,[12]*3)["missed"]


def test_seed_disagreement():
    hit={-12:3,12:3,32:0}
    assert robust(hit,[32]*3,[[12]*3]*3)==(True,True)
    assert robust(hit,[32]*3,[[12]*3,[12]*3,[-12]*3])==(True,False)
    assert robust(hit,[12,32,32],[[12]*3]*3)==(False,False)


def test_specificity_needs_control_success_and_equal_picks():
    a=dict(choices=[32]*3,corrected=True)
    b=dict(choices=[32]*3,hits={32:3})
    assert specific(a,b)
    assert not specific(a,b|dict(choices=[12]*3))
    assert not specific(a,b|dict(hits={32:2}))
    assert not specific(a|dict(corrected=False),b)


def test_missing_data_fail_closed():
    with pytest.raises(ValueError):
        classify({12:3,32:0},32,[12]*3)
    with pytest.raises(ValueError):
        classify({-12:0,12:3,32:0},32,[12]*2)


def test_forbidden_arguments():
    assert tuple(inspect.signature(predict).parameters)==("entry","packet")
    assert tuple(inspect.signature(substitute).parameters)==("panel","nest","issued","hands")


def test_same_transport_same_nest():
    nest=torch.rand(3,128,128)
    hands=[SimpleNamespace(wrist=torch.zeros_like(nest),fingers=torch.zeros(4,3)) for _ in COMMANDS]
    logits=torch.tensor([1.,3.,2.])
    def head(code,image):
        assert torch.equal(nest.expand(3,-1,-1,-1),image)
        return logits
    teacher=SimpleNamespace(reader=lambda x,y:torch.zeros(3,4),head=head)
    w=torch.tensor([.9,.01,.2])
    obs=substitute({0:SimpleNamespace(teacher=teacher)},nest,{"0":{"transport":w.tolist()}},hands)["0"]
    assert obs["transport"]==w.tolist()
    assert obs["choices"]=={"seat":12,"weighted":-12}


def test_frozen_tie_rule():
    assert rank(COMMANDS,torch.ones(3),torch.zeros(3))["choices"]["weighted"]==-12
