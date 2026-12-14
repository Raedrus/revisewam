from collections import OrderedDict
import torch
import numpy as np
from training.revision_v2.compact import visible,content
from training.revision_v2.choice_audit import pair_report,reversal
from training.revision_v2.failure_audit import breakdown,reason
from training.revision_v2.choice_metrics import paired


def test_compact_visible_storage_without_implicit_rows():
    backing=torch.arange(480.).reshape(30,16)
    backing[4,8]=float("nan")
    m={"banks":{"forecast":[dict(key=backing[4],valid=torch.tensor([False,True]))]},
       "weights":OrderedDict(alpha=backing[::10,::3])}
    small=visible(m)
    assert content(small)==content(m)
    value=small["banks"]["forecast"][0]["key"]
    assert value.untyped_storage().nbytes()==16*4 and torch.isnan(value[8])
    backing[0,0]=-100.
    assert content(small)!=content(m)


def test_all_failed_menus_and_unequal_controls():
    panels=[]
    for i in range(2):
        for layout in ("IO","OI"):
            y=[False,False,False] if i else [layout=="OI",layout=="IO",False]
            panels.append(dict(draw=i,layout=layout,y=y,indices={"core":1,"direct":0}))
    x=pair_report(panels)
    assert x["direct"]["changes"]==4 and x["direct"]["gains"]==x["direct"]["losses"]==1
    assert x["direct"]["n"]==4 and x["direct"]["groups"]==2 and x["direct"]["avoidable_misses"]==1
    assert reversal(panels)==dict(matched_draws=[0,1],reversals=[0],no_winner=2)
    score={"index":1,"values":[.1,.6,.1],"per_seed":[[.1,.6,.1]]*3}
    r=paired([p|dict(decisions={"core":score}) for p in panels],"core",3)
    assert r["selected"]==1 and r["n"]==4 and r["all_action_calibration"]["n"]==12


def test_bad_clearance_never_becomes_success_by_visual_vote():
    gap=dict(open_command=10,measured=15,final_gap_mm=23.,held_open=False)
    fail=reason(dict(status="withdrawn"),gap,dict(unaided=False))
    assert fail=="closed_again"
    r=breakdown([dict(observed=True,grade=False,motion=gap,reason=fail,failed_checks=["gripper_clear"])])
    assert r["false_positive"]==1 and r["physical"]==0 and r["sensor_positive"]==1

