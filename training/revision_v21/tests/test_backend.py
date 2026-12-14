from dataclasses import replace
import pytest
from training.revision_v21.backend import Registry
from training.revision_v21.compatibility import FIELDS,PERMISSIONS,affected
from training.revision_v21.tests.test_revision import snapshots
from training.revision_v21.tests.test_admission import allocation
from training.revision_v21.admission import Admission
from training.revision_v2.contracts import digest,load,serial


def initial(tmp_path,n=100,limit=None):
    reg=Registry(tmp_path/"archive")
    base,children,proof=snapshots()
    allowance=limit if limit is not None else 2*(n*16+1)
    assert reg.initialize({k:k.encode() for k in FIELDS},["held-out"],2,allowance).identity==base.identity
    for k,v in children.items():
        scope=affected(PERMISSIONS[k])
        reg.store.put({f:((k+f) if f in scope else f).encode() for f in FIELDS})
    rule=Admission(.05,.85,.12,20,{k:[1,12] for k in children})
    def begin(a="sensor-shift",g="fit1",rule=rule):
        return reg.begin(a,"C1",children,proof,[g],1,.05,dict(SELECT=[n,n],VERIFY=[n,n]),rule)
    return reg,base,children,begin


def panel(case,stage,c,n=100):
    rows=list(allocation(c,stage,n))
    case.reserve(stage,rows)
    return case.close(stage,[replace(x,sensor_y=x.partition=="protected" or x.arm=="SCORE") for x in rows])


def test_interrupt_and_resume(tmp_path):
    reg,p,c,begin=initial(tmp_path)
    with pytest.raises(ValueError):
        begin(rule=None)
    first=begin()
    slots=list(allocation(c,"SELECT",100))
    first.reserve("SELECT",slots)
    with pytest.raises(ValueError):
        reg.seal()
    first.interrupt()
    summary=reg.seal()
    assert summary["active"]==p.identity and summary["budget"]==2001
    for alarm,g in (("other","fit1"),("other",slots[0].group),("sensor-shift","novel")):
        with pytest.raises(ValueError):
            begin(alarm,g)
    second=begin("other","new")
    with pytest.raises(ValueError):
        second.reserve("SELECT",[replace(x,group=x.group+"new") for x in slots])
    assert not (second.path/"SELECT-charged.json").exists()
    second.interrupt()
    reg.seal()
    assert reg.state()[2] is None


def test_candidate_restore_and_corruption(tmp_path):
    reg,p,c,begin=initial(tmp_path)
    case=begin()
    assert panel(case,"SELECT",c)=="SCORE"
    chosen={k:c[k] for k in ("KEEP","SCORE")}
    with pytest.raises(ValueError):
        case.reserve("VERIFY",[replace(x,authority="free") for x in allocation(chosen,"VERIFY",100)])
    assert panel(case,"VERIFY",chosen)=="SCORE"
    assert reg.state()[0]["active"]==p.identity
    record=reg.seal()
    assert record["active"]==c["SCORE"].identity and record["budget"]==1601
    fresh=Registry(reg.path)
    assert record==fresh.state()[0]
    fresh.store.materialize(record["active"],tmp_path/"current")
    assert (tmp_path/"current"/"score").read_bytes()==b"SCOREscore"
    assert digest(tmp_path/"current"/"core")==dict(p.entries)["core"]
    path=case.path/"VERIFY-result.json"
    d=load(path)
    d["rows"][0]["sensor_y"]=True
    path.write_bytes(serial(d))
    with pytest.raises(ValueError):
        fresh.state()


def test_denied_budget_and_object_change(tmp_path):
    reg,p,c,begin=initial(tmp_path,limit=1600)
    with pytest.raises(ValueError):
        begin()
    assert not (reg.path/"0").exists()
    (reg.path/"objects"/dict(p.entries)["core"]).write_bytes(b"bad")
    with pytest.raises(ValueError):
        reg.state()
