"""Synthetic, archival calibration and integrity checks only."""
import inspect,json
import numpy as np
import pytest
import torch
from training.revision_confirmation.protocol import (schedule,check_roles,require,CAL,BUNDLE,ARMS,
    FIXED,REGIMES,PROTECT,CANDIDATE,DRAWS,COMMANDS,read,verify,RADIUS,HERE,digest)
from training.revision_confirmation.policy import Policy,select
from training.revision_confirmation.rank import score,support,stripped
from training.revision_confirmation.boundary import sensor_packet
from training.revision_confirmation.gates import decide
from training.revision_adaptation.rank import load_locked
from training.revision_adaptation.adapters import fingerprint
from training.revision_selective.routing import gallery


def test_population():
    m=schedule()
    check_roles(m)
    assert m["count"]==1944 and len(m["scenes"])==216
    for x in m["scenes"][6:12]:
        x["reset_jitter"]=m["scenes"][0]["reset_jitter"]
    with pytest.raises(ValueError):
        check_roles(m)


def test_corrupt_schedule():
    m=schedule()
    m["scenes"][0]["jobs"][0]["command"]=m["scenes"][0]["jobs"][1]["command"]
    with pytest.raises(ValueError):
        check_roles(m)


def test_same_skills():
    for k in ("setup","collect","record","boundary","sensors","decision"):
        assert digest(HERE/f"{k}.py")==digest(HERE.parent/"revision_selective"/f"{k}.py")
    assert len(set(ARMS))==len(ARMS)==22
    assert list(inspect.signature(Policy.predict).parameters)==["self","workspace","wrist","joints","rollback"]


def test_limit():
    old=np.ones((72,2))
    q=np.zeros(2)
    new=np.zeros((6,2))
    assert support(q,old,new)["accepted"]
    assert not support(q,new,new)["accepted"]
    assert not support(q,old,new+.5)["accepted"]


def sample():
    cells=[]
    for s in range(3):
        for d in range(1,37):
            for r in REGIMES:
                win=int(r.endswith("_16"))
                old=int(r in PROTECT)
                cells.append(dict(seed=s,draw=d,regime=r,v3=old,support_retrieval=old+win,
                   before=32 if r=="IO_16" else 12,chosen=12 if r=="IO_16" else -12,
                   gain=win,loss=0,saved=old,exposed=old,**dict.fromkeys(FIXED,0)))
    return cells


def test_thresholds():
    cells=sample()
    result=decide(cells)
    assert result["statistical_and_engineering_pass"] and result["paired"]["mean"]==pytest.approx(2/18)
    assert result["paired"]["critical"]==pytest.approx(2.030107928)
    cells[0].update(support_retrieval=0,loss=1,saved=0)
    assert not decide(cells)["gates"]["retention"]
    with pytest.raises(ValueError):
        decide(cells[:-1])


def test_insufficient_evidence():
    cells=sample()
    for x in cells:
        x["saved"]=0
        if x["draw"]>8 and x["regime"]=="IO_16":
            x["chosen"]=32
            x["gain"]=x[CANDIDATE]=0
    verdict=decide(cells)
    assert not verdict["gates"]["restraint"] and not verdict["gates"]["IO_16"]
    assert not verdict["statistical_and_engineering_pass"]


@torch.no_grad()
def test_all_arms_and_stripped_replay():
    verify(BUNDLE,read(BUNDLE/"seal.json"))
    panel,net,banks=load_locked()
    before=fingerprint(panel,net)
    policies={s:Policy(s,net=net) for s in panel}
    for folder in sorted((CAL/"starts").iterdir()):
        p=sensor_packet(folder)
        r=score(p,panel,net,banks,policies)
        assert json.loads(json.dumps(r))==score(stripped(folder),panel,net,banks,policies,True)
        assert r["routing"]["accepted"]
        for s in panel:
            aa=r["arms"][str(s)]
            assert aa[CANDIDATE]==aa["matched_knn"]
            assert aa["support_local_ridge"]==aa["no_replay"]
            assert aa["support_G"]==aa["primary"]
            assert aa["support_mean"]==r["mean"][str(s)]
            assert aa["v3"]==policies[s].score(p,rollback=True)["scores"]
    assert before==fingerprint(panel,net)
    assert read(BUNDLE/"proof.json")["radius"]==RADIUS
    with pytest.raises(ValueError):
        policies[0].score({"metadata":1})


def test_fail_closed_on_unsupported_input():
    from training.revision_study.contracts import Start
    p=sensor_packet(next((CAL/"starts").iterdir()))
    with pytest.raises(ValueError):
        Start(p.ws_pickup,p.wr_start,p.q_start*float("nan"),p.tip_start,p.carry_goal,p.nest_crop)
