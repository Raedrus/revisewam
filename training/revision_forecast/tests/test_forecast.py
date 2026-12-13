from itertools import permutations
import pytest
import torch
from training.revision_forecast.fit import kernels,solve,compile_map,radius
from training.revision_forecast.predict import cells
from training.revision_forecast.study import Forecast,COMMANDS,contrasts
from training.revision_forecast.report import difference_error,decide
from training.revision_internals.evaluate import ridge
from training.revision_study.contracts import GOALS


def test_design():
    jobs=Forecast().schedule()["scenes"]
    assert len(jobs)==15 and len({t for j in jobs for t in j["branches"].values()})==45
    for i in range(3):
        block=[j for j in jobs if j["reset"]==i]
        assert len({tuple(j["reset_jitter"]) for j in block})==1
        assert {(j["layout"],j["stop_gap_mm"]) for j in block}=={
            ("near",None),("IO",None),("OI",None),("IO",.8),("OI",.8)}


def test_no_single_action_success_claim():
    rows=Forecast().schedule()["scenes"]
    for j in rows:
        j["status"]=["seated","failed","failed"]
    assert not contrasts(rows)["passed"]
    for j in rows:
        if j["layout"]=="IO" and j["pickup_condition"]=="close":
            j["status"]=["failed","seated","failed"]
    assert contrasts(rows)["passed"]
    for j in rows:
        if j["reset"]==2:
            j["status"]=["failed"]*3
    assert not contrasts(rows)["passed"]


def test_radius_never_pairs_same_session():
    x=torch.tensor([[0.],[0.],[1.],[1.]])
    assert radius(x,["a","a","b","b"])==1.
    with pytest.raises(ValueError):
        radius(x,["a"]*4)


def test_compile_reproduces_dual():
    gen=torch.Generator().manual_seed(19)
    x,y,z=[torch.randn(*shape,generator=gen) for shape in ((24,12),(24,4),(3,12))]
    k,off=kernels(x,{0:list(range(24))})
    w,b=compile_map(y.double().mean(0,keepdim=True),solve(k,y[None].double()),off)
    torch.testing.assert_close((z.double()@w[0]+b[0]).float(),ridge(x,y,z),atol=1e-6,rtol=0)


@pytest.mark.parametrize("i",[0,1])
def test_strict_cells(i):
    goal=torch.tensor(GOALS[i])
    for menu in permutations(COMMANDS):
        assert cells(menu,goal)==[3*i+COMMANDS.index(c) for c in menu]
    with pytest.raises(ValueError):
        cells([12,12,32],goal)


def test_pair_error_is_not_calibration_error():
    assert difference_error([0.,.5,.5],[.5,1.,1.])==0.
    assert difference_error([0.,.5,.5],[.5,0.,.5])==.5


def test_transfer_is_not_utility():
    data=[dict(seed=s,arm=a,hits=3,losses=0,pair_mse=0 if a=="aware" else .1,
               mse=0 if a=="aware" else .01)
          for s in "012" for a in ("aware","lookup","shuffled","original","code","incumbent","fixed_-12","fixed_12","fixed_32")]
    decision=decide(data,data,True)
    assert decision["transfer"] and not decision["useful"]
    for row in data:
        if row["arm"]=="aware": row["hits"]=4
    assert decide(data,data,True)["useful"] and not decide(data,data,False)["useful"]
    next(t for t in data if t["arm"]=="aware")["losses"]=1
    assert not decide(data,data,True)["useful"]
