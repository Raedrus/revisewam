import inspect,json,copy
import pytest
import numpy as np
import torch
from training.revision_selective.protocol import (ARMS,CORE,COMMANDS,EXPERTS,schedule,split,ROUTES,FIXED)
from training.revision_selective.routing import choose,closest,gallery
from training.revision_selective.rank import route,load_locked
from training.revision_selective.gates import checks
from training.revision_selective.calibrate import control
from training.revision_adaptation.fit import packet
from training.revision_adaptation.lock import mock_start


def bank():
    return dict(keys=np.zeros((12,12288)),errors=np.zeros((12,3,3)),radius=np.array(.5))


def test_roles():
    a,b=schedule(True),schedule(False)
    split(a,b)
    assert [len(i["scenes"]) for i in (a,b)]==[12,56]
    for j in b["scenes"]:
        for c in COMMANDS:
            assert sorted(t["position"] for t in j["jobs"] if t["command"]==c)==[0,1,2]
    for j in b["scenes"][:7]:
        j["reset_jitter"]=a["scenes"][0]["reset_jitter"]
    with pytest.raises(ValueError):
        split(a,b)


def test_radius_and_fallback():
    t=bank()
    q=np.zeros(12288)
    p=t["keys"][:6]
    old=np.ones((72,len(q)))
    for s in range(3):
        t["errors"][:,s,:]=1
        t["errors"][:,s,s]=0
    out=choose(q,old,p,t)
    assert [x["routes"]["selector"] for x in out["seeds"].values()]==list(EXPERTS)
    for data in (choose(q,p,p,t),choose(q,old,p+.02,t)):
        assert not data["accepted"]
        assert data["seeds"]["1"]["routes"]["selector"]=="v3"
        assert data["seeds"]["1"]["routes"]["local_only"]=="matched_knn"
    assert choose(q,old,p,bank())["seeds"]["2"]["routes"]["selector"]=="v3"
    with pytest.raises(ValueError):
        choose(q,old,p,t|{"gap":1})
    with pytest.raises(ValueError):
        choose(q+np.nan,old,p,t)


def test_boundary_ties():
    t=bank()
    t["keys"][1:,0]=1.
    t["errors"][1:]=.5
    assert np.allclose(closest(np.zeros(12288),t["keys"],t["errors"]),1/3)
    assert "execute_place" not in inspect.getsource(control)
    assert list(inspect.signature(choose).parameters)==["q","old","practice","table","alt"]


def test_decision():
    rows=[dict(regime=r,draw=d,loss=0,saved=int(r=="IO_4"),chosen=12 if r=="IO_16" else -12,
        before=32 if r=="IO_16" else 12,v3=0,selector=1,matched_knn=1,primary=1,
        route="matched_knn",support_retrieval=1,support_G=1,**dict.fromkeys(FIXED,0))
        for r in CORE for d in range(1,9)]
    gates=checks(rows)["gates"]
    assert gates["useful"] and not gates["three_way"]
    rows[0]["loss"]=1
    assert not checks(rows)["gates"]["preservation"]
    with pytest.raises(ValueError):
        checks(rows[:-1])


@torch.no_grad()
def test_locked():
    panel,net,banks=load_locked()
    images=gallery(banks)
    fixture=mock_start(packet(12),24)
    t=bank()
    a=route(fixture,panel,net,banks,t,images)
    assert a==json.loads(json.dumps(route(fixture,panel,net,banks,t,images,True)))
    for s in a["arms"]:
        assert len(a["arms"][s])==len(ARMS)==17
        for r in ROUTES:
            assert a["arms"][s][r]==a["arms"][s][a["routing"]["seeds"][s]["routes"][r]]
