import pytest
import torch
from training.revision_routing.route import propose
from training.revision_routing.fresh import corrected
from training.revision_routing.predict import neighbors

def block(**arms):
    return {k:[v]*3 if isinstance(v,(int,float)) else v for k,v in
            dict({"keep":0,"scorer":0,"hand":0,"forecast":0,
                  "observed":0,"remove":0,"available":1},**arms).items()}

def test_missing_and_coverage():
    assert propose([])["route"]=="unresolved"
    assert propose([block(available=0)])["route"]=="coverage"
    assert propose([block(keep=1),block(available=0)])["route"]=="keep"

@pytest.mark.parametrize("bad",[[0,0],[1,2,0],[1,0,float("nan")]])
def test_reject_invalid(bad):
    with pytest.raises(ValueError):
        propose([block(hand=bad)])

def test_no_case_identifier():
    with pytest.raises(ValueError):
        propose([block()|{"case":"legacy"}])

def test_no_single_block_or_seed():
    assert propose([block(scorer=1)])["route"]=="unresolved"
    assert propose([block(scorer=[0,1,0])]*2)["route"]=="unresolved"
    assert propose([block(keep=.5,scorer=[1,1,0])]*2)["route"]=="unresolved"

def test_historical_repair_and_tie():
    assert propose([block(scorer=1,forecast=1,observed=1,hand=1)]*2)["route"]=="scorer"

def test_forecast_requires_rescue():
    assert propose([block(forecast=1)]*2)["route"]=="unresolved"
    assert propose([block(forecast=1,observed=1)]*2)["route"]=="forecast"

def test_measurement_must_beat_simpler_and_ablated():
    assert propose([block(hand=1,remove=1)]*2)["route"]=="unresolved"
    assert propose([block(hand=1,scorer=[0,0,1])]*2)["route"]=="hand"
    assert propose([block(hand=1,scorer=[0,1,1])]*2)["route"]=="scorer"

def test_fixed_transfer_and_full_stroke():
    base=torch.tensor([1.,8.,3.])
    full,first=corrected(base,28.)
    short,second=corrected(base,9.)
    assert torch.equal(base,full) and first==12
    assert short.tolist()==[1.,1.,8.] and second==32
    assert base.tolist()==[1.,8.,3.]

def test_neighbors_exclude_other_goals_and_commands():
    im=torch.zeros(1,3,128,128)
    a=torch.arange(5.)[:,None,None].expand(5,3,256)
    mem=dict(workspace=a,wrist=a,cmd=torch.tensor([[0],[1],[1],[1],[1]]),
             goal=torch.tensor([[0],[1],[0],[0],[0]]))
    assert neighbors(mem,im,im,torch.tensor([[1]]),torch.tensor([[0]])).tolist()==[[2,3,4]]
