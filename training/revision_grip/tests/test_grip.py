import pytest
import torch
from training.revision_grip.study import Grip,verdict,CENTER
from training.revision_grip.probe import kernel,ridge,near_neighbor


def test_fixed_design():
    study = Grip()
    plan = study.schedule()
    assert plan==study.schedule() and plan["count"]==36
    for i in range(3):
        block = [j for j in plan["scenes"] if j["reset"]==i]
        assert {r["layout"] for r in block}=={"near","far","IO","OI"}
        assert len({tuple(r["reset_jitter"]) for r in block})==1
        d = block[0]["reset_jitter"]
        assert all(abs(t-c)<=b for t,c,b in zip(d,CENTER,study.BOUNDS))
        assert all(sorted(j["order"])==[-12,12,32] for j in block)


def data(*seeds):
    return [dict(reset=i,informative=True,guides=True,wrong=list(v)) for i,v in enumerate(seeds)]


def test_gate_rejects_different_seed_pairs_and_skipped_final():
    assert not verdict(data([0,1],[0,1],[]))["repeated"]
    assert not verdict(data([0],[0],[0,2]))["repeated"]
    assert verdict(data([0,2],[],[0,2]))["recurring_seeds"]==[0,2]
    assert verdict(data([0,2],[],[0,2]))["repeated"]


def test_no_credit_for_unsolvable_start():
    rows = data([0,1,2],[0,1,2],[0,1,2])
    rows[-1]["informative"] = False
    assert not verdict(rows)["supported"] and not verdict(rows)["repeated"]
    with pytest.raises(ValueError):
        verdict(rows[1:])


def test_probe_training_excludes_all_evaluation_features():
    torch.manual_seed(13)
    x = torch.rand(14,5)
    k = kernel(x,8)
    y = torch.randint(2,(8,)).float()
    x[10:] += 9
    k2 = kernel(x,8)
    torch.testing.assert_close(k[:10],k2[:10])
    torch.testing.assert_close(ridge(k,y)[:10],ridge(k2,y)[:10])
    assert ((ridge(k,y)>=0)&(ridge(k,y)<=1)).all()


def test_same_reset_excluded():
    v = torch.tensor([[0.],[1.],[10.],[11.]])
    a = near_neighbor(v,[0,1,0,1],[0,0,1,1])
    assert [r["hit"] for r in a]==[1,0,0,1]
    assert all(r["different"]>=9 for r in a)
    assert near_neighbor(v*0,[0,1,0,1],[0,0,1,1])[0]["hit"]==.5
