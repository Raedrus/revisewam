from collections import Counter
import pytest
from training.revision_panel.protocol import allocation,schedule,N,REGIMES,COMMANDS,HERE,digest,OUT
from training.revision_panel.splits import split_check
from training.revision_panel.gates import classify,decide
from training.revision_panel.results import aggregate


def test_role_isolation():
    m=schedule()
    assert m==schedule() and len(m["scenes"])==36
    roles=allocation()
    split_check(m,roles)
    m["scenes"][0]["reset_jitter"]=roles["evaluation"]["draws"][0]
    with pytest.raises(ValueError):
        split_check(m,roles)
    roles["adaptation"]["draws"][1]=roles["evaluation"]["draws"][0]
    with pytest.raises(ValueError):
        split_check(schedule(),roles)


def test_role_activation():
    roles=allocation()
    roles["evaluation"]["status"]="active"
    with pytest.raises(ValueError):
        split_check(schedule(),roles)


def test_factorial_schedule():
    m=schedule()
    assert len({a["trial"] for j in m["scenes"] for a in j["jobs"]})==324
    assert Counter((j["regime"],j["reset"]%N) for j in m["scenes"])=={
        (k,i):1 for k in REGIMES for i in range(N)}
    for b in range(N):
        group=[j for j in m["scenes"] if j["block"]==b]
        assert {j["regime"] for j in group}==set(REGIMES)
        assert len({tuple(j["reset_jitter"]) for j in group})==1
        for j in group:
            assert (j["layout"],j["stop_gap_mm"])==REGIMES[j["regime"]]
            assert (j["support"]=="flat2")==bool(j["stop_gap_mm"] in (4,16))
            assert j["guide_mm"]==([24,35] if j["layout"]=="IO" else [35,24])
            for k in ("rep","position"):
                assert {(x["command"],x[k]) for x in j["jobs"]}=={(c,i) for c in COMMANDS for i in range(3)}


def test_unchanged_paths():
    from training.revision_panel import collect,rank,boundary
    assert collect.OUT==rank.OUT==boundary.OUT==OUT
    for name in ("rank","decision","record","collect","boundary"):
        f=HERE/(name+".py")
        assert digest(f)==digest(HERE.parent/"revision_attribution"/f.name)


def cell(seats,choice,sub):
    hits=dict(zip(COMMANDS,seats))
    return classify(hits,[choice]*3,[[sub]*3]*3)|dict(hits=hits)


def test_not_a_rescue():
    assert not cell([0,0,0],32,12)["miss"]
    assert not cell([0,2,0],32,12)["corrected"]
    assert not cell([0,3,1],32,12)["direct"]
    assert not cell([0,3,0],32,32)["corrected"]
    assert not cell([0,3,0],32,None)["corrected"]
    assert not classify({-12:0,12:3,32:0},[32]*3,[[12]*3,[12]*3,[12,12,32]])["corrected"]
    assert cell([0,3,0],32,12)["direct"]


def fixture():
    sample=[cell([0,3,0],12,12),cell([3,0,0],-12,-12),cell([0,1,3],32,32),
            cell([0,3,0],32,12),cell([3,0,0],-12,-12),cell([0,0,0],32,32)]
    return {(i,k):v for i in range(1,N+1) for k,v in zip(REGIMES,sample)}


def test_unique_control_is_stricter_than_retention():
    cells=fixture()
    _,r=decide(cells)
    assert r["core"] and r["passed"]["close_retained"] and not r["passed"]["close_exclusive"]
    assert r["passed"]["guide_flip"] and r["passed"]["oi16"]
    for i in range(1,6):
        cells[i,"IO_16"]=cell([0,2,0],32,12)
    assert not decide(cells)[1]["core"]


def test_flip_needs_two_of_same_direction():
    cells=fixture()
    for i in range(3,N+1):
        cells[i,"OI_16"]=cell([0,0,0],32,32)
    cells[2,"OI_16"]=cell([0,0,3],32,32)
    assert not decide(cells)[1]["passed"]["guide_flip"]
    cells.pop((1,"IO_free"))
    with pytest.raises(ValueError):
        decide(cells)


def test_best_fixed_across_whole_panel():
    events=[dict(seed="0",choice=c,hit=1,after=c,sub_hit=1,wins=1,**{"win-12":int(c==-12),"win12":int(c==12),"win32":0})
            for c in (12,-12)]
    r=aggregate("all",events)
    assert r["chosen"]==2 and r["best_fixed"]==1
    events[1].update(after=None,sub_hit=None)
    assert aggregate("all",events)["sub_hits"] is None
