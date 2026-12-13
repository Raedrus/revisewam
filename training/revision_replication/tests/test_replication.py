import pytest
from training.revision_replication.protocol import schedule,PARENT,HERE,COMMANDS,read,digest
from training.revision_replication.gates import exact_case,paired,decision


def test_fresh_draws_and_pairing():
    m=schedule()
    assert m==schedule()
    earlier=read(PARENT/"manifest.json")
    old={tuple(j["reset_jitter"]) for j in earlier["scenes"]}
    new={tuple(j["reset_jitter"]) for j in m["scenes"]}
    assert not new & old and len(new)==8
    assert len({x["trial"] for j in m["scenes"] for x in j["jobs"]})==144
    assert all(m[k]==earlier[k] for k in ("commands","capture","breakaway"))
    for i in range(8):
        a,b=[j for j in m["scenes"] if j["block"]==i]
        assert a["reset_jitter"]==b["reset_jitter"]
        assert {a["stop_gap_mm"],b["stop_gap_mm"]}=={4,16}
        for j in (a,b):
            assert j["support"]=="flat2"
            ref=next(x for x in earlier["scenes"] if x["support"]=="flat2" and x["stop_gap_mm"]==j["stop_gap_mm"])
            for k in ("side","layout","guide_mm","body_mm","carry_goal_pose","lip_mm","pickup_condition"):
                assert j[k]==ref[k]
            for field in ("position","rep"):
                assert {(x["command"],x[field]) for x in j["jobs"]}=={(c,i) for c in COMMANDS for i in range(3)}


def test_source_equality_and_private_outputs():
    from training.revision_replication import collect,sensors,boundary,evaluate,rank,protocol
    for mod in (collect,sensors,boundary,evaluate,rank):
        assert mod.OUT==protocol.OUT!=PARENT
    for name in ("collect","record","rank","decision","setup","sensors","boundary","evaluate"):
        assert digest(HERE/(name+".py"))==digest(HERE.parent/"revision_attribution"/(name+".py"))


def test_no_credit_for_reverse_or_mixed_miss():
    hits={-12:0,12:3,32:0}
    assert exact_case(hits,[32]*3,[[12]*3]*3)==(True,True)
    for h in ({32:1},{12:2}):
        assert exact_case(hits|h,[32]*3,[[12]*3]*3)==(False,False)
    assert exact_case(hits,[-12]*3,[[12]*3]*3)==(False,False)
    assert exact_case(hits,[32]*3,[[-12]*3]*3)==(True,False)


def test_every_replay_required():
    for v in (None,32,-12):
        assert exact_case({-12:0,12:3,32:0},[32]*3,[[12]*3,[12,v,12],[12]*3])==(True,False)
    with pytest.raises(ValueError):
        exact_case({-12:0,12:3,32:0},[32]*3,[[12]*2]*3)


def test_no_gap_pooling():
    rows=[dict(block=b,corrected4=True,corrected16=b==1,reversal=False) for b in range(1,9)]
    d=decision(rows,{-12:0,12:15,32:8},[15]*3,[8]*3)
    assert not d["replicated"] and not d["replay_beats_fixed"]
    rows[1]["corrected16"]=True
    d=decision(rows,{-12:0,12:15,32:8},[16,16,15],[8]*3)
    assert d["replicated"] and not d["replay_beats_fixed"] and not d["repeated_reversal"]


def test_strict_reversal():
    data={(b,g):dict(miss=False,fix=False,choices=[32]*3,
        hits={-12:0,12:3 if g==16 else 0,32:3 if g==4 else 0}) for b in range(1,9) for g in (4,16)}
    assert all(x["reversal"] for x in paired(data))
    data[1,4]["hits"][12]=1
    assert not paired(data)[0]["reversal"]
    del data[1,4]
    with pytest.raises(ValueError):
        paired(data)
