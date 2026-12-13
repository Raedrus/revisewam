from types import SimpleNamespace
import numpy as np
import pytest
import torch
from training.revision_discovery.data import folds,grouped_pairs
from training.revision_discovery.models import CANDIDATES,Interaction,OldState,normalize,train_steps
from training.revision_discovery.forecast import starts
from training.revision_discovery.select_revision import better,choose,recommend,block_loss
from training.revision_discovery.diagnose import classify,pick,physical_support
from training.revision_discovery.views import bounds,CROPS


def test_preparation_folds():
    rows=[SimpleNamespace(split="train",source="pool",group=str(i//2),session=str(i//2),
                          trial_id=str(i)) for i in range(8)]
    assert folds(rows).tolist()==[0,0,1,1,2,2,3,3]
    rows[1].session="1"
    with pytest.raises(ValueError):folds(rows)
    rows[1].split="development"
    with pytest.raises(ValueError):folds(rows)


def test_pairs_require_shared_session_and_fixture_and_different_action():
    meta=[("s","a",12),("s","a",32),("s","a",12),("s","b",32),("t","a",32)]
    assert grouped_pairs(meta,[1,0,0,0,0])==[(0,1)]


def test_no_future_read(tmp_path):
    import cv2
    r=SimpleNamespace(folder=tmp_path,command=12,goal=(.34,-.115,0.))
    for name in ("start-workspace","start-wrist"):
        cv2.imwrite(str(tmp_path/(name+".png")),np.zeros((960,1280,3),np.uint8))
    np.savez(tmp_path/"encoders.npz",q_start=np.zeros(9,np.float32),tip_start=np.zeros(3,np.float32))
    assert len(starts([r]))==6


def test_held_out_observations_cannot_change_normalization():
    x=torch.tensor([[0.],[2.],[100.]])
    y,mu,sigma=normalize(x,[0,1],.01)
    assert mu.item()==1 and sigma.item()==1 and y[-1].item()==6


@pytest.mark.parametrize("arm",CANDIDATES)
def test_modalities_and_frozen_gradient(arm):
    torch.manual_seed(0)
    m=Interaction(arm)
    old=OldState().requires_grad_(False)
    x=torch.rand(5,3,256)
    f=torch.rand(5,4,3)
    v=torch.rand(5,32)
    c=torch.rand(5,4)
    code=m.measure(x,f)
    assert code.shape==(5,int(arm[-1]))
    if arm.startswith("finger"):assert torch.equal(code,m.measure(x+1,f))
    if arm.startswith("wrist"):assert torch.equal(code,m.measure(x,f+1))
    before=old(c,v)
    train_steps(m,lambda:(m.term(m.measure(x,f),v)+old(c,v)).square().mean(),steps=1)
    assert torch.equal(before,old(c,v)) and all(p.grad is None for p in old.parameters())
    assert not any(p.requires_grad for p in m.parameters())


def test_session_weighting_and_rejection():
    ids=["a","b","c"]
    d={x:dict(session=i//2,y=int(i==2)) for i,x in enumerate(ids)}
    assert block_loss(ids,[-50]*3,d)==pytest.approx(.5)
    with pytest.raises(ValueError):block_loss(["a","a"],[0.,0.],d)
    with pytest.raises(ValueError):better([0,0,0],[[0,0,float("nan")]])


def test_select_narrowest_target_or_none():
    scores={a:[.12]*3 for a in ("keep","old","old_plus","generic_1","generic_2",*CANDIDATES)}
    scores.update(wrist_1=[.09]*3,joint_2=[.08]*3)
    losses=dict(folds=scores,development=scores)
    drift={k:[0.]*3 for k in CANDIDATES}
    transfer={k:[dict(mean=1,command_goal=.9,sensor=.75,forecast=.6)]*3 for k in CANDIDATES}
    assert choose(losses,drift,transfer)["shortlist"]==["wrist_1","joint_2"]
    drift["wrist_1"]=[.3]
    transfer["joint_2"][0]["forecast"]=1.1
    assert not choose(losses,drift,transfer)["shortlist"]


def test_router_veto_and_positive_paths():
    screen=dict(old_state=["old"],shortlist=["wrist_1"])
    evidence=dict(keep=dict(old_loss=.1,loss=.4,cost=0))
    args=dict(coverage=True,avoidable=True,forecast_supported=True,confirmed=evidence)
    def result():
        return recommend(screen,**args)["action"]
    assert result()=="keep"
    evidence["scorer"]=dict(old_loss=.1,loss=.3,cost=1,beats_direct=True,fresh_paired_gain=True)
    assert result()=="scorer"
    evidence["forecast"]=evidence["scorer"]|dict(loss=.2,old_loss=.2)
    assert result()=="scorer"
    evidence["forecast"]["old_loss"]=.1
    assert result()=="forecast"
    evidence["new_target"]=evidence["forecast"]|dict(loss=.1,beats_old_repairs=True,target="wrist_1")
    assert result()=="forecast"
    evidence["new_target"]["removal_hurts"]=True
    assert result()=="new_target"
    args["coverage"]=False
    assert result()=="keep"


def test_partial_vs_coverage_and_swaps():
    assert classify([False,None,False],12,32)=="partial_diagnosis"
    assert classify([False,False,False],12,32)=="coverage_incident"
    assert classify([False,False,True],12,32)=="rescue"
    assert classify([False,True,False],12,32)=="harm"
    assert pick(torch.zeros(3),torch.ones(3))==-12
    with pytest.raises(ValueError):pick(torch.tensor([0.,float("nan"),0.]),torch.ones(3))
    assert not physical_support()


def test_actual_cutoff():
    rgb=np.zeros((960,1280,3))
    assert rgb[bounds(rgb,CROPS["reader"])].shape==(231,512,3)
    assert rgb[bounds(rgb,CROPS["workspace"])].shape==(360,360,3)


def test_proposals_are_balanced_and_never_issued():
    from training.revision_discovery.schedule import menus
    rows=[dict(source=s,priority=k,sessions=3,cost=4) for s in ("a","b") for k in (2,4)]
    result=menus(rows)
    assert result==menus(rows)
    assert result["executed"]==0 and result["proposed_executions_per_arm"]==8
    assert [r["priority"] for r in result["active"]]==[4,4]
    assert {r["source"] for r in result["coverage_balanced_random"]}=={"a","b"}
    with pytest.raises(ValueError):
        menus([dict(rows[0],sessions=1)])
