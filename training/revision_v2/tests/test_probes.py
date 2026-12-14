import numpy as np
import pytest
from training.revision_v2.contracts import load,GOALS
from training.revision_v2.effects import add_probe_rows,DEVELOP,ARCHIVE,add_archive_rows,add_interventions
from training.revision_v2.cohorts import Register,ownership
from training.revision_v2.probes import action,hand
from training.revision_v2.readouts import grouped,shift,four_pc
from training.revision_v2 import cohorts


def schedule(monkeypatch):
    monkeypatch.setattr(cohorts,"scheduled",lambda:[])
    monkeypatch.setattr(cohorts,"historical",lambda:set())
    dev=load(DEVELOP)
    bank=Register("probes",dev["seed"])
    assert add_probe_rows(bank,dev)==len(bank.rows)==176
    assert len(ownership(bank.rows))==12
    return bank.rows


def test_rescue_requires_unambiguous_paired_misses(monkeypatch):
    a=[r|dict(aligned=True,task=False) for r in schedule(monkeypatch) if r["role"]=="dev_action"]
    plan=load(DEVELOP)["action"]
    for r in a:
        if r["goal"]==[22,13] and r["draw"]<2 and r["gap"]==4:
            r["task"]=True
    assert action(a,plan)["passed"]
    idx=next(i for i,r in enumerate(a) if r["draw"]==1 and r["gap"]==4 and r["goal"]==[-12,13])
    a[idx]["task"]=None
    assert not action(a,plan)["passed"]
    a[idx].update(task=False,aligned=False)
    assert not action(a,plan)["passed"]


def test_no_fake_advantage_on_all_failures(monkeypatch):
    rows=[r|dict(task=False,pose=None,aligned=False,arrival=False,opening=None)
            for r in schedule(monkeypatch) if r["role"]=="dev_hand"]
    result=hand(rows,load(DEVELOP)["hand"])
    assert not result["passed"] and result["status"]=="insufficient"


def test_fold_labels_and_scaling(monkeypatch):
    rows=[r|dict(task=r["mode"]=="raised") for r in schedule(monkeypatch) if r["role"]=="dev_hand"]
    rng=np.random.default_rng(900)
    p=rng.normal(size=(64,6144))
    p[:,0]=np.array([r["task"] for r in rows])*100
    X=rng.normal(size=(64,4))
    V=rng.normal(size=(64,32))
    train=np.array([i for i,r in enumerate(rows) if r["draw"]!=3])
    test=np.setdiff1d(np.arange(64),train)
    ids=shift(rows,test,72)
    assert set(ids[test])==set(test)
    assert all(rows[i]["layout"]==rows[ids[i]]["layout"] and
               rows[i]["repeat"]==rows[ids[i]]["repeat"] and i!=ids[i] for i in test)
    a=four_pc(p,train)[train]
    permuted=p.copy()
    permuted[test]*=-50
    np.testing.assert_allclose(a,four_pc(permuted,train)[train])
    cfg=load(DEVELOP)["hand"]|{"C_grid":[.1]}
    panel=grouped(rows,X,V,p,cfg)
    assert all(r["draw"] not in r["train_draws"] for r in panel["folds"])
    assert panel["n"]==64 and len(panel["by_draw"])==8
    assert panel["loss"]["nested"]<panel["loss"]["old"]


def test_upstream_separation(monkeypatch):
    old=schedule(monkeypatch)
    cfg=load(ARCHIVE)
    b=Register("archive",cfg["seed"])
    assert add_archive_rows(b,cfg)==352
    assert all((r["layout"]=="tray")==r["role"].startswith("A_") for r in b.rows)
    d=Register("interventions",cfg["seed"]+1)
    assert add_interventions(d,cfg)==54
    assert len(ownership(old+b.rows+d.rows))==50
