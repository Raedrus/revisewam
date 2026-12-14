import numpy as np
import pytest
from training.revision_v21.opening import schedule, usable, PLAN, load, TRAIN, TEST, Trace, StopPractice, Guarded
from training.revision_v21.opening_score import summary


def test_preopening_observation_age():
    assert usable(119,117,0)
    assert not usable(119,116,0)
    assert not usable(119,120,0)
    assert not usable(191,190,100)
    assert not usable(191,189,190)


def test_practice_stops_after_first_request(monkeypatch):
    import training.revision_v21.opening as mod
    saved=[]
    monkeypatch.setattr(mod,"png",lambda path,image:saved.append((path,image)))
    monkeypatch.setattr(Guarded,"step",lambda self,u:self.targets.append(u))
    x=object.__new__(Trace)
    vars(x).update(targets=[None]*123,stage=2,q=[np.r_[np.zeros(7),.012,.012]],frames=[122],
                      views=[None,"last"],info={"boundaries":{"arrival":11}},folder=PLAN.parent,practice=True)
    with pytest.raises(StopPractice):
        Trace.step(x,np.r_[np.zeros(7),.023,.023])
    assert x.info["request"]==123 and x.info["request_exposure"]==122 and len(x.targets)==124
    assert saved==[(PLAN.parent/"request-wrist.png","last")]


def test_same_pairs_and_untouched_controls():
    rows=schedule(load(PLAN),set())
    assert not {r['group'] for r in rows if r['role']==TRAIN}&{r['group'] for r in rows if r['role']==TEST}
    a=[dict(**r,matched=True,status="withdrawn",D=True,W=True,Y=r["variant"]=="conditioned",
            request_mm=0. if r["variant"]=="conditioned" else 1.,arrival_mm=0.) for r in rows if r["role"]==TEST]
    s=summary(a,"Y")
    assert s["both_racks"]==6 and s["repeated"] and s["lower_support_error"]
    for r in a:
        if r["mode"]=="flat2" and r["variant"]=="constant":
            r["Y"]=None
            r["request_mm"]=None
    t=summary(a,"Y")
    assert not t["repeated"] and not t["lower_support_error"]
    with pytest.raises(ValueError):
        summary(a[1:],"Y")
