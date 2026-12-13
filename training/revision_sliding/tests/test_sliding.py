import pytest
import numpy as np
import torch
from training.revision_sliding.study import Sliding,PHASES,COMMANDS,support
from training.revision_sliding.sensors import station,GOALS,load,start,infer
from training.revision_sliding.audit import no_files
from training.revision_sliding.fit import eligible
from training.revision_sliding.report import count,gates
from training.revision_study.contracts import load_start
from training.revision_placement.collect import PARENT


def test_no_shared_starts():
    jobs=[j for phase in PHASES for j in Sliding(phase).schedule()["scenes"]]
    assert len({tuple(j["reset_jitter"]) for j in jobs})==len({j["session_id"] for j in jobs})==24
    assert len({t for j in jobs for t in j["branches"].values()})==72
    assert all(sorted(j["order"])==list(COMMANDS) and j["layout"]=="near" for j in jobs)


@pytest.mark.parametrize("idx",[0,1])
def test_rgb_only_without_stored_tip_or_nest(tmp_path,idx):
    import json
    import shutil
    jobs=json.loads((PARENT/"manifest.json").read_bytes())["scenes"]
    job=next(j for j in jobs if j["side"]==("left","right")[idx])
    original=PARENT/"starts"/job["scene_id"]
    ref=load_start(original,GOALS[idx],original)
    for name in ("start-workspace.png","start-wrist.png"):
        shutil.copy(original/name,tmp_path/name)
    np.savez(tmp_path/"encoders.npz",q_start=ref.q_start.numpy())
    measured=load(tmp_path)
    assert all(torch.equal(getattr(ref,k),getattr(measured,k)) for k in ref.__slots__)
    np.savez(tmp_path/"encoders.npz",q_start=ref.q_start.numpy(),tip_start=np.full(3,np.nan),q_arrival_hist=[99])
    (tmp_path/"prepickup-nest-crop.png").write_bytes(b"invalid")
    (tmp_path/"ground-truth.json").write_text('{"seated": true}')
    poison=load(tmp_path)
    assert all(torch.equal(getattr(measured,k),getattr(poison,k)) for k in measured.__slots__)


@pytest.mark.parametrize("xy",[(0,0),(.34,0),(np.nan,.115)])
def test_no_goal_fallback(xy):
    with pytest.raises(ValueError):
        station(xy)


def test_read_guard():
    with no_files(),pytest.raises(AssertionError):
        open("/tmp/invalid")


def test_support_requires_late_and_sole_winner():
    rows=[dict(reset=i,status=["seated","failed","failed"] if i in (0,1) else ["failed"]*3,
               outcomes=[{"arrived":True}]*3) for i in range(6)]
    assert not support(rows)["passed"]
    rows[4]["status"]=["seated","failed","partial_seat"]
    assert not support(rows)["passed"]
    rows[4]["status"][-1]="failed"
    assert support(rows)["passed"]


def test_eligibility_keeps_all_misses_and_drops_whole_unknown_group():
    jobs=Sliding("train").schedule()["scenes"]
    labels={tid:int(j["reset"]<4 and c=="-12") for j in jobs for c,tid in j["branches"].items()}
    arrived=dict.fromkeys(labels,True)
    assert len(eligible(jobs,labels,arrived))==12
    for j in jobs:
        if j["reset"] in (4,5):
            labels[j["branches"]["32"]]=None
    assert len(eligible(jobs,labels,arrived))==10
    arrived[next(j["branches"]["12"] for j in jobs if j["reset"]==2)]=False
    with pytest.raises(ValueError):
        eligible(jobs,labels,arrived)


def test_no_available_winner_and_tie():
    assert count([1,1,0],[0,0,0])==dict(choice=-12,hit=0,tied=True)


def test_representation_requires_generic_advantage_and_retention():
    metrics=[dict(seed=s,arm=a,folds=.01 if a in ("joint","generic") else .2,
                  dev=.01 if a in ("joint","generic") else .2,history=.02,guides=6,
                  fold_hits=int(a=="joint"),dev_hits=int(a=="joint"))
             for s in "012" for a in ("scorer","capacity","generic","joint","v3","removed")]
    assert not gates(metrics,True)["joint"]["placement_only"]
    for m in metrics:
        if m["arm"]=="generic":
            m.update(dev=.1,folds=.1)
    assert gates(metrics,True)["joint"]["placement_only"]
    assert not gates(metrics,False)["joint"]["placement_only"]
    next(m for m in metrics if m["arm"]=="joint")["guides"]=5
    assert not gates(metrics,True)["joint"]["placement_only"]
