import ast
import io
import numpy as np
import pytest
from training.revision_v21.contracts import HERE,load
from training.revision_v21.inspector_teacher import disjoint,fit_only
from training.revision_v21.inspector_collect import allocate,PLAN
from training.revision_v21.inspector_matched_teacher import authorize
from training.revision_v21.inspector_fit import train
from training.revision_v21.inspector_rgb import SHAPE,descriptor,reply,evaluate,decode,FIELDS
from training.revision_v21.matched_fit import fit
from training.revision_v21.matched_rgb import unpack,measures,assess
from training.revision_v21.matched_lock import category,packet
from training.revision_v21.matched_audit import pair_summary,describe,ARMS


def assignments():
    return allocate(load(PLAN),set(),np.ones((7,9)))


def test_reviewer_registry_and_temporal_siblings():
    a=assignments()
    assert len(a)==448 and len(set(r["group"] for r in a))==96
    items=[dict(id=r["slot"]) for r in a[:192]]
    m=authorize(a,items)
    for g in set(r["group"] for r in m.values()):
        members=[r for r in m.values() if r["group"]==g]
        assert len(set(tuple(x["anchor"]) for x in members))==1
        assert len(set(tuple(x["position"]) for x in members))==1
        assert len(set(x["shim_mm"] for x in members))==6
    with pytest.raises(ValueError):
        authorize(a,[dict(id=a[-1]["slot"]),*items[1:]])
    with pytest.raises(ValueError):
        authorize(a,items[1:]+items[-1:])
    for key in ("slot","jitter","group"):
        with pytest.raises(ValueError):
            disjoint(a[:1],[dict(a[-1],**{key:a[0][key]})])
    eligible=[dict(x,role="judge_fit",group=x["slot"]) for x in a[::6][:48]]
    assert len(fit_only(eligible))==48
    with pytest.raises(ValueError):
        fit_only(eligible+[dict(eligible[0],role="judge_cal")])
    with pytest.raises(ValueError):
        fit_only([dict(x,role="actor_valid") for x in eligible])


def test_feature_and_review_wire():
    x=np.zeros(SHAPE,np.uint8)
    assert descriptor(x) is None
    with pytest.raises(ValueError):
        descriptor(x.astype(float))
    with pytest.raises(ValueError):
        descriptor(x[:2])
    for model in (reply,assess):
        with pytest.raises(ValueError):
            model(x.tobytes()+b"truth",*([None] if model is reply else [None,None]))
    with pytest.raises(ValueError):
        category(None,dict(rgb=x,score=True))
    assert category(lambda img:{"dense":{"call":"u","range_mm":[0.,0.]}},packet(x))=="u"


def test_foreign_teacher_payload():
    f=io.BytesIO()
    np.savez(f,**{k:np.zeros(v) for k,v in FIELDS.items()},pose=np.zeros(3))
    with pytest.raises(ValueError):
        decode(f.getvalue())
    with pytest.raises(ValueError):
        unpack(f.getvalue())


def test_classification_and_height_veto():
    rng=np.random.default_rng(40)
    z=rng.normal(size=(32,80))
    labels=["s"]*16+["m"]*16
    y=np.arange(32)%2
    m=decode(train(z,labels,np.stack([y,y,y],1)))
    assert evaluate(None,m)[0]==b"u"
    z0=np.zeros(80)
    w=np.zeros_like(m["weights"])
    w[0]=[6.,0.,3.,0.]
    assert evaluate(z0,dict(m,weights=w,center=z0))[0]==b"u"
    assert evaluate(z0,dict(m,weights=w,center=z0,use_mm=np.zeros(1)))[0]==b"s"
    w[0,2]=0.
    assert evaluate(z0,dict(m,weights=w,center=z0))[0]==b"s"


def test_inference_dependency_whitelist():
    for name in ("matched_rgb","inspector_rgb"):
        for node in ast.walk(ast.parse((HERE/(name+".py")).read_text())):
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                names=[x.name for x in node.names] if isinstance(node,ast.Import) else [node.module]
                assert set(names)<={"numpy","cv2","io","hashlib","pathlib","struct","multiprocessing.connection",
                                   "sys","inspector_rgb"}
    for name in ("actors","motor_worker","router","route_actor","monitor","forks",
                 "planner","forecast","rollout","events","belief","relabel","executor","bridge","handoff"):
        src=(HERE/(name+".py")).read_text()
        assert all(k not in src for k in ("inspector_teacher","inspector_matched_teacher","matched_audit",
                                          "initial-targets.json","fixture_seat_evaluation","audit_only"))


def test_change_only_auxiliary_target():
    h=np.tile([.0,.65,1.15,1.95,2.65,3.8],32)
    g=np.repeat(np.arange(32),6)
    mm=np.stack([h,h,h*0],1)
    z=(np.arange(80)[None,:]+h[:,None]).astype(float)
    a=unpack(fit(z,h<1.5,g,mm))
    b=unpack(fit(z,h<1.5,g,mm*2))
    np.testing.assert_array_equal(a["weights"][:,:,0],b["weights"][:,:,0])
    assert not np.array_equal(a["weights"][:,:,1:],b["weights"][:,:,1:])
    assert measures(z[0],a,None)[1][0]==b"s"
    assert measures(z[-1],a,None)[1][0]==b"m"
    assert np.allclose(measures(z[-1],a,None)[1][3],3.8,atol=.02)


def test_matched_denominator_and_no_credit_for_nonrelease():
    def row(seat,tip,gap,eligible=True):
        return dict(group="p",eligible=eligible,clear=eligible,graded=True,
            seat=seat,slight=not seat,physical=seat and eligible,
            credit=dict.fromkeys(ARMS,seat and eligible),calls=dict.fromkeys(ARMS,"s" if seat else "m"),
            predicted=dict.fromkeys(("top","near","dense")),tip_mm=[tip,0.,0.],gap_mm=gap)
    rows=[row(True,0.,58),row(False,1.,59),row(False,1.01,58),row(False,.9,59.01),row(True,.2,40,False)]
    pairs=pair_summary(rows,"dense")
    assert pairs["available"]==3 and pairs["matched"]==pairs["correct"]==1
    a=describe(rows,False)["dense"]
    assert a["starts"]==a["settled"]["n"]==5
    assert a["eligible"]["n"]==4 and a["credited"]==1 and a["false_credit"]==0
    assert "credited" not in describe(rows,True)["dense"]
