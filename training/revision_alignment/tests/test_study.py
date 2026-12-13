from collections import Counter
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training.revision_alignment import study
from training.revision_alignment.audit import contrast, distinct, rank


def test_matched_design():
    s=study.Alignment()
    plan=s.schedule()
    assert plan==s.schedule()
    assert len(plan["scenes"])==24 and plan["count"]==72
    study.protocol.check_history(plan,[])
    by_order=Counter()
    for b in range(12):
        j,k=[j for j in plan["scenes"] if j["reset"]==b]
        assert j["order"]==k["order"] and j["reset_jitter"]==k["reset_jitter"]
        assert {j["body_mm"],k["body_mm"]}=={104,142}
        assert j["session_id"]==k["session_id"]
        assert all(abs(v)<=bound for v,bound in zip(j["reset_jitter"],plan["jitter_bounds"],strict=True))
        by_order[tuple(j["order"])]+=1
    assert by_order=={p:2 for p in permutations(study.COMMANDS)}


def test_contrasts_do_not_count_marginal_differences():
    zero=dict(dx_mm=0.,pitch_deg=0.)
    assert contrast(zero,dict(dx_mm=.25,pitch_deg=-.35))["tilt_contrast"]
    assert not contrast(zero,dict(dx_mm=.251,pitch_deg=-.35))["tilt_contrast"]
    assert contrast(zero,dict(dx_mm=-.65,pitch_deg=.15))["x_contrast"]
    assert not contrast(zero,dict(dx_mm=-.65,pitch_deg=.151))["x_contrast"]


def test_disjoint_pairs_and_half_credit():
    assert distinct([(0,5),(0,6),(1,5)])==[(0,6),(1,5)]
    assert len(distinct([(0,5),(0,6)]))==1
    assert not distinct([])
    assert rank([1.,2.,1.],[True,True,False])==1.5
    assert rank([1.,2.],[False,False]) is None


def test_pose_logger_passes_through_and_records_only_third_observation(tmp_path,monkeypatch):
    rgb={"wrist":np.zeros((1,1,3))}
    q=np.arange(9.)
    scene=SimpleNamespace(payload=SimpleNamespace(data=SimpleNamespace(root_link_state_w=torch.ones(1,13))))
    runner=SimpleNamespace(scene=scene,observe=lambda: (rgb,q))
    monkeypatch.setattr(study.panel,"build_runner",lambda *args:runner)
    job=dict(order=[12,32,-12],branches={"12":"first","32":"second","-12":"third"})
    r=study.build_runner(None,None,job,tmp_path,"execute")
    for i in range(12):
        scene.step_index=i
        a,b=r.observe()
        assert a is rgb and b is q
    folder=tmp_path/"interventions"
    assert len(list(folder.iterdir()))==3
    assert [study.read(folder/f"arrival-{key}.json")["tick"] for key in job["branches"].values()]==[2,6,10]
