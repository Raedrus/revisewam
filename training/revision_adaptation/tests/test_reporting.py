"""Post-registration checks use no real outcomes."""
import pytest
import numpy as np
from training.revision_adaptation.results import collect,aggregate,difference,features
from training.revision_adaptation.protocol import ARMS,FIXED,COMMANDS
from training.revision_adaptation.splits import disjoint
from training.revision_adaptation.audit import independent_gate


def fake():
    spec=dict(scenes=[dict(scene_id="s",block=0,regime="IO_16",reset=0)])
    records=[dict(scene="s",trial=str((i,c)),rep=i,command=c,seated=int(c==12 and i!=2),
                  released=int(c!=32),arrived=1,status="partial_seat" if c==12 and i==2 else "other")
             for i in range(3) for c in COMMANDS]
    def make(arm):
        cmd=FIXED.get(arm,12 if arm=="primary" else 32)
        info=dict(choices=dict(weighted=cmd))
        if arm not in FIXED:
            info.update(transport=[.9]*3,weighted=[.8 if c==cmd else .1 for c in COMMANDS],
                        code=[[.1]*4]*3)
        return info
    ranks=dict(s=dict(arms={str(s):{a:make(a) for a in ARMS} for s in range(3)}))
    hand={str(s):make("primary") for s in range(3)}
    return spec,records,ranks,dict(s=[hand,hand,None])


def test_menu_accounting():
    cells,changes,events=collect(*fake())
    assert len(events)==117 and cells[0]["sole"] is None
    assert all(x["benefit"] and x["net"]==2 for x in changes)
    def stats(name):
        return aggregate("IO_16",name,0,[r for r in events if r["seed"]==0 and r["arm"]==name])
    p,v,o=map(stats,("primary","v3","observed"))
    assert (p["hits"],p["no_win"],p["regret"],p["partial"],p["ties"])==(2,1,0,1,1)
    assert o["available"]==p["common_menus"]==2 and o["hits"]==2
    assert v["regret"]==2 and v["withheld"]==3 and v["margin_mae"]==pytest.approx(1.4)
    assert stats("fixed_12")["brier"] is None
    assert p["brier"]==pytest.approx((2*(.04+.01+.01)+.64+.01+.01)/9)


def test_missing_branch_or_duplicate():
    spec,tr,ranks,subs=fake()
    with pytest.raises(ValueError):
        collect(spec,tr[:-1],ranks,subs)
    with pytest.raises(ValueError):
        collect(spec,[*tr[:-1],tr[0]],ranks,subs)


def test_diagnostic_signs_and_scales():
    assert difference([.3,.5,.1],"IO_16")==pytest.approx(.4)
    assert difference([.3,.5,.1],"OI_16")==pytest.approx(-.2)
    r=dict(weighted=[0,1,.55],code=np.zeros((3,4)))
    z=features(r,r,dict(r,code=np.eye(3,4)),[0,1,0],"OI_16")
    assert z["mse"]==.25 and z["saturated"]==2 and z["drift"]==0


def test_group_locks_and_independent_rules():
    disjoint(dict(archive=[1,1],practice=[2],evaluation=[3]))
    with pytest.raises(ValueError):
        disjoint(dict(archive=[1,1],practice=[2],evaluation=[1]))
    seats={k:np.zeros((8,6),int) for k in ARMS}
    seats["primary"][:,3:5]=1
    switches={"IO_16":[1,2],"OI_16":[3,4]}
    m={k:{3:int(k!="primary"),4:int(k!="primary")} for k in ARMS}
    assert all(independent_gate(seats,0,switches,m,m).values())
    seats["matched_knn"][:4]=seats["primary"][:4]
    result=independent_gate(seats,1,switches,m,m)
    assert not result["learned_over_reuse"] and not result["retention"]


def test_wire_format_keeps_precision_and_rejects_modified_donor():
    import json
    from training.revision_adaptation.grade_json import normalize
    triples=[(0,.3333333333333333,.00000000000000012345)]
    data={"x":{"donors":{"0":{"12":{"matched_knn":triples}}},"weighted":[1e-7,.7,.2]}}
    original=json.dumps(data)
    assert data!=json.loads(original)
    assert normalize(data)==1 and data==json.loads(original)
    assert json.dumps(data)==original
    data["x"]["donors"]["0"]["12"]["matched_knn"][0][0]=1
    assert json.dumps(data)!=original
    with pytest.raises(ValueError):
        normalize(data)
