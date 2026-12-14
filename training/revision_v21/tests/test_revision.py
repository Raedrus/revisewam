from dataclasses import replace
import pytest
from training.revision_v2.contracts import digest,load
from training.revision_v21.monitor import Monitor21,ForecastReceipt,representation
from training.revision_v21.compatibility import Snapshot,validate,FIELDS,PERMISSIONS,STUDIES,DEPENDENCIES,affected
from training.revision_v21.forks import Round,Score


def test_signed_and_delayed():
    assert representation(.9,.4,True)<.5 and representation(.4,.9,True)>.5
    ns={"availability":.1,"score":.25,"alias":.5}
    m=Monitor21("model1",ns,500)
    for t in range(1,72):
        f={k:ForecastReceipt(str(t),"model1",t*3,t*3-1,k) for k in ns}
        d=m.block(str(t),f,t*3+1,dict(availability=0.,score=.15 if t<30 else .99,alias=None if t==3 else .4))
        if d["crossing"]:
            assert t>=30 and d["crossing"]==["score"]
            break
    assert m.alarm and d["conditional_arl_floor"] is None and d["suspended"]==["alias"]
    with pytest.raises(ValueError):
        m.block(str(t),f,t*3+1,ns)


def snapshots():
    base={k:digest(k.encode()) for k in FIELDS}
    parent=Snapshot(tuple(base.items()))
    children,proof={},{}
    for arm in STUDIES["C1"]:
        scope=affected(PERMISSIONS[arm])
        x={k:digest((arm+k).encode()) if k in scope else base[k] for k in base}
        children[arm]=Snapshot(tuple(x.items()))
        proof[arm]={k:dict(key=x[k],parent=parent.identity,
                    inputs={j:x[j] for j in scope if k in DEPENDENCIES.get(j,set())})
                    for k in scope-PERMISSIONS[arm]}
    return parent,children,proof


def batch(role,children):
    out=[]
    for part in ("new","protected"):
        for arm,c in children.items():
            g=role+"-"+part
            out.append(Score(role,g,g+"-"+arm,g,part,arm,c.identity,"2",None))
    return out


@pytest.mark.parametrize("failure",["interruption","tie","protection","clean"])
def test_transaction(tmp_path,failure):
    parent,children,proof=snapshots()
    with pytest.raises(ValueError):
        validate("C1","EXTEND",parent,children["EXTEND"],{})
    with pytest.raises(ValueError):
        validate("C1","ROUTER",parent,parent,{})
    directory=tmp_path/"round"
    r=Round(directory)
    r.start("C1",parent,children,proof,["fit1"],.01,dict(SELECT=[1,1],VERIFY=[1,1]))
    select=batch("SELECT",children)
    r.reserve("SELECT",select)
    with pytest.raises(FileExistsError):
        r.reserve("SELECT",select)
    if failure=="interruption":
        r.interrupt()
        assert Round(directory).current()==parent.identity
        assert len(load(directory/"SELECT-charged.json")["rows"])==12
        with pytest.raises(ValueError):
            r.close("SELECT",select)
        return
    winners=["EXTEND","SCORE"] if failure=="tie" else ["EXTEND"]
    c=r.close("SELECT",[replace(x,sensor_y=x.partition=="protected" or x.arm in winners) for x in select])
    assert r.current()==parent.identity
    verify=batch("VERIFY",{k:children[k] for k in ("KEEP","EXTEND")})
    if failure=="tie":
        assert c=="KEEP"
        with pytest.raises(ValueError):
            r.reserve("VERIFY",verify)
        return
    with pytest.raises(ValueError):
        r.reserve("VERIFY",[replace(x,group="SELECT-"+x.partition) for x in verify])
    assert c=="EXTEND"
    r.reserve("VERIFY",verify)
    r.close("VERIFY",[replace(x,sensor_y=(x.arm=="EXTEND") if x.partition=="new" else
                   (x.arm=="KEEP" or failure!="protection")) for x in verify])
    expected=children["EXTEND"] if failure=="clean" else parent
    assert Round(directory).current()==expected.identity
    with pytest.raises((FileExistsError,ValueError)):
        r.reserve("VERIFY",verify)
