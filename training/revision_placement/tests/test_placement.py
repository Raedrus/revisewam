from copy import deepcopy
from itertools import product
import torch
import pytest
from training.revision_placement.collect import design,HOLDS,check_geometry
from training.revision_placement.grade import gate
from training.revision_placement.fit import module,tensors,evaluate,ARMS


def test_split_and_matching():
    stages = design()["stages"]
    assert stages==design()["stages"]
    rows=[j for jobs in stages.values() for j in jobs]
    assert len({t for j in rows for t in j["branches"].values()})==96
    assert len({j["session_id"] for j in rows})==len({tuple(j["reset_jitter"]) for j in rows})==12
    for phase,items in stages.items():
        for j in items:
            same = [k for k in items if k["session_id"]==j["session_id"]]
            assert len(same)==2 and {k["fixture"] for k in same}=={"A","B"}
            assert all(k["reset_jitter"]==j["reset_jitter"] and set(k["order"])==set(HOLDS) for k in same)


def cases(winners):
    return [dict(fixture="B",reset=b,hold=h,offset=h,arrived=True,status="seated" if h==k else "failed")
            for b,k in enumerate(winners) for h in HOLDS]


def test_require_two_and_last():
    assert gate(cases([-21,None,-21]))["passed"]
    assert gate(cases([2,2,2]))["passed"]
    assert not gate(cases([-21,-21,2]))["passed"]
    assert not gate(cases([-21,-21,None]))["passed"]


@pytest.mark.parametrize("key,value",[("arrived",False),("offset",None),("offset",-14)])
def test_bad_hold_blocks_qualification(key,value):
    rows=cases([-21,-21,-21])
    rows[8][key]=value
    assert not gate(rows)["passed"]


def test_normalizer_has_no_eval_dependency_and_removal_is_exact():
    torch.manual_seed(34)
    x=[torch.randn(8,*shape) for shape in ((4,),(32,),(3,128,128),(4,3))]
    normalized,n=tensors(*x,torch.arange(6))
    for t in x: t[6:] += 11
    new,stats=tensors(*x,torch.arange(6))
    for k in n:
        torch.testing.assert_close(n[k],stats[k])
        torch.testing.assert_close(normalized[k][:6],new[k][:6])
    state={k:module(k).state_dict() for k in ARMS}
    state["mean"]=torch.tensor([0.])
    pred=evaluate(state,new,torch.randn(8))
    assert torch.equal(pred["scorer"],pred["removed"])
    assert torch.equal(pred["scorer"],pred["constant"])


@pytest.mark.parametrize("labels,scores,expected", [
    ((0,0),(1.,0.),"none"), ((1,1),(0.,1.),"both"), ((1,0),(1.,1.),"tie"),
    ((0,1),(1.,0.),"miss"), ((1,0),(-1.,-2.),"hit"), ((0,1),(-2.,-1.),"hit")])
def test_sole_winner(labels,scores,expected):
    from training.revision_placement.report import pair
    assert pair(labels,scores)==expected


def test_comparison_separates_pair_from_full_menu():
    from training.revision_placement.report import prepared
    group = [dict(trial=h,fixture="B",reset=0,hold=h) for h in HOLDS]
    labels = dict(zip(HOLDS,(1,0,1,0)))
    logits = {h:dict(scorer=x,removed=x) for h,x in zip(HOLDS,(0.,1.,2.,-1.))}
    rows = []
    loss = prepared(group,logits,labels,"scorer",0,"dev",rows)
    assert rows[0]["target"]=="miss" and rows[0]["familiar"]=="hit"
    assert rows[0]["seat"]==1 and rows[0]["choice"]==-12 and 0<loss<1


def test_matched_sliding_panel_preserves_b_resets_and_original_menu():
    from training.revision_placement.transfer import Matched
    expected = {j["scene_id"]:j for j in design()["stages"]["development"] if j["fixture"]=="B"}
    jobs = Matched().schedule()["scenes"]
    assert len(jobs)==3 and {j["matched_scene"] for j in jobs}==set(expected)
    for j in jobs:
        parent = expected[j["matched_scene"]]
        assert j["layout"]=="near" and j["guide_mm"]==[38,38] and j["lip_mm"]==12
        assert j["reset_jitter"]==parent["reset_jitter"] and j["reset"]==parent["reset"]
        assert set(j["order"])=={-12,12,32} and set(j["branches"].values()).isdisjoint(parent["branches"].values())
