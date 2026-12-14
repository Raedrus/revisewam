from dataclasses import replace
from itertools import product
import pytest
from training.revision_v21.admission import Admission,robust
from training.revision_v21.forks import Round,Score
from training.revision_v21.tests.test_revision import snapshots
from training.revision_v2.contracts import load


def test_unknown_bounds_cover_every_completion():
    x=list(product((False,True,None),repeat=2))
    m=robust(x)
    for mapping in product((False,True),repeat=6):
        seq=iter(mapping)
        a,b=zip(*[(next(seq) if i is None else i,next(seq) if j is None else j) for i,j in x])
        diff=(sum(b)-sum(a))/len(x)
        prop=sum(not j and i for i,j in zip(a,b))/sum(a)
        assert m["lower"]<=diff<=m["upper"]
        assert prop<=m["adverse"]/(m["kept"]+m["adverse"])


def allocation(models,role,n):
    for part in ("new","protected"):
        for j in range(n):
            key=f"{role}-{part}-{j}"
            for arm,model in models.items():
                yield Score(role,key,key+arm,key,part,arm,model.identity,"trial",None)


@pytest.mark.parametrize("n,expected",[(3,"KEEP"),(200,"EXTEND")])
def test_precommitted_uncertainty_and_tie_break(tmp_path,n,expected):
    p,children,dep=snapshots()
    rule=Admission(.05,.85,.06,20,{k:[1 if k=="EXTEND" else 10,12] for k in children})
    case=Round(tmp_path/"experiment")
    case.start("C1",p,children,dep,[],.05,dict(SELECT=[n,n],VERIFY=[n,n]),admission=rule)
    def panel(name,d):
        schedule=list(allocation(d,name,n))
        case.reserve(name,schedule)
        return case.close(name,[replace(v,sensor_y=v.partition=="protected" or v.arm in ("SCORE","EXTEND"))
                                for v in schedule])
    assert panel("SELECT",children)==expected
    assert case.current()==p.identity
    assert load(case.path/"SELECT-result.json")["bounds"]["arms"]["EXTEND"]["gain_lower"]<1
    if expected=="EXTEND":
        assert panel("VERIFY",{k:children[k] for k in ("KEEP","EXTEND")})==expected
        assert case.current()==children[expected].identity
