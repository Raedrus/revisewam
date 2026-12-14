from collections import Counter
import numpy as np
import pytest
from training.revision_v2.contracts import load
from training.revision_v21.contrast_diagnosis import split
from training.revision_v21.height_analysis import summary
from training.revision_v21.height_probe import PLAN as HEIGHT, assign as heights
from training.revision_v21.carry_fit import PLAN, TRAIN, TEST, regress, study
from training.revision_v21.carry_probe import assign
from training.revision_v21.carry_score import summaries


def test_compensation_terms_have_signed_units():
    r=split(348,347,-2,-3)
    assert r==dict(aim=6.,tracking=-1.,change=-1.,total=4.)


def test_height_rescues_require_independent_repeats():
    cfg=load(HEIGHT)
    starts=heights(cfg,set())
    rows=[dict(**x,matched=True,y=x["goal"][1]==15 and x["replicate"]==0) for x in starts]
    report=summary(rows,"y")
    assert report["overall"]["gain"]["15"]==16
    assert report["overall"]["repeated_gain_parents"]["15"]==0
    for r in rows:
        r["y"]=None if r["goal"][1]==13 else True
    assert summary(rows,"y")["overall"]["gain"]["15"]==0
    for r in rows:
        r["y"]=r["goal"][1]==15
    assert summary(rows,"y")["families"]["flat2-IO"]["repeated_gain_parents"]["15"]==4
    with pytest.raises(ValueError):
        summary(rows[:-1]+[rows[0]],"y")


def test_dedicated_practice_and_arm_pairing():
    cfg=load(PLAN)
    rows=assign(cfg,set())
    a,b=[[r for r in rows if r["role"]==k] for k in (TRAIN,TEST)]
    assert len(a)==24 and len(b)==72
    assert {r["layout"] for r in a}=={"IO"}
    assert not {r["group"] for r in a}&{r["group"] for r in b}
    assert set(Counter(r["match"] for r in b).values())=={3}
    with pytest.raises(ValueError):
        assign(cfg,{tuple(a[0]["jitter"])})


def test_endpoint_learning_has_no_label_argument_and_fixed_cv():
    x=np.ones((24,3))
    x[1::2,1]=2
    y=np.where(x[:,1]==1,1.,-6.)
    rewards=regress(x,y)
    assert np.allclose(rewards["constant"],[-2.5,0.,0.])
    assert np.all(x@rewards["parent"]==0.)
    assert np.max(abs(x@rewards["conditioned"]-y))<.16
    examples=[dict(x=row,error_mm=-v,group=str(i//2)) for i,(row,v) in enumerate(zip(x,y))]
    a=study(examples)
    b=study([dict(r,label=False,privileged_grade=42,fixture="unused") for r in examples])
    assert a==b and a["heldout_mae_mm"]["conditioned"]<.2
    with pytest.raises(ValueError):
        study(examples[:17])
    with pytest.raises(ValueError):
        study([dict(r,error_mm=15.) for r in examples])
    with pytest.raises(ValueError):
        regress(x,np.full(24,np.nan))



def test_motor_victory_requires_fresh_pairs_and_retention():
    data=[dict(**r,Y=(r["mode"]=="free" or r["variant"]=="conditioned"),status="withdrawn",
               matched=True,consistent=True,A=True,W=True) for r in assign(load(PLAN),set()) if r["role"]==TEST]
    assert summaries(data,"Y")["both_layout_gains"]==6
    next(r for r in data if r["mode"]=="free" and r["variant"]=="conditioned")["Y"]=False
    assert not summaries(data,"Y")["repeated"]
    for r in data:
        if r["mode"]=="flat2" and r["variant"]=="parent":
            r["Y"]=None
    assert summaries(data,"Y")["both_layout_gains"]==0


def test_wrist_reproduction_packet_excludes_other_fields():
    from training.revision_v21.carry_rgb_replay import decode, BYTES
    b=bytes(BYTES)
    assert [a.shape for a in decode(b)]==[(960,1280,3),(960,1280,3),(5,9)]
    for wrong in (b[:-1],b+b"false",{"images":b,"clearance":1.2},bytearray(b)):
        with pytest.raises(ValueError):
            decode(wrong)
    with pytest.raises(ValueError):
        decode(b[:-4]+np.array([np.nan],"<f4").tobytes())


def test_practice_learner_has_no_task_evaluator_or_inspector():
    import ast
    from training.revision_v21.contracts import HERE
    for module in ("carry_rgb_replay","carry_fit","carry_run"):
        src=(HERE/(module+".py")).read_text()
        for t in ast.walk(ast.parse(src)):
            if isinstance(t,(ast.Import,ast.ImportFrom)):
                for k in ([t.module] if isinstance(t,ast.ImportFrom) else [e.name for e in t.names]):
                    assert not any(b in k for b in ("inspector","fixture_seat_evaluation","matched_audit","reviewer",
                                                   "demonstrator","isaaclab","carry_score"))
    from training.revision_v21.carry_run import allowed
    assert all("outputs/" not in str(f) and "reports/" not in str(f) for f in allowed())
    assert all(f.name not in {"audit.py","terminal.py","carry_fit.py","matched_rgb.py","review.py","scene.py"}
               for f in allowed())
