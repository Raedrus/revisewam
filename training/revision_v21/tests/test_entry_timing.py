from collections import deque
import numpy as np
from training.revision_v21 import entry_timing as e


def test_entry_schedule():
    roster=e.allocate(e.load(e.PLAN),set())
    assert len(roster)==24 and len({v["group"] for v in roster})==8
    assert {r["jitter"][2] for r in roster}=={-34,-26,-18,-10,10,18,26,34}
    assert all(r["mode"]=="free" and r["gap"] is None for r in roster)
    for g in set(r["group"] for r in roster):
        assert sorted(r["goal"][0] for r in roster if r["group"]==g)==[-12,0,12]


def test_keeps_natural_frame_without_dispatch(monkeypatch,tmp_path):
    trace=object.__new__(e.EntryTrace)
    trace.info={"boundaries":{"arrival":100}}
    trace.folder=tmp_path
    trace.recent=deque([(k,k,k+1,k+2) for k in range(66,100,3)],maxlen=12)
    names={}
    monkeypatch.setattr(e,"png",lambda path,x:names.update({path.name:x}))
    trace.retain()
    assert trace.info["early"]==75
    assert names=={"early-workspace.png":75,"early-wrist.png":76,"early-comparison.png":77}
