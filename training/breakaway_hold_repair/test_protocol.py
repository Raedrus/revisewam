from itertools import product

import pytest

from .protocol import COUNTS, design, distinct, pickup_design
from .smoke import smoke_gate


@pytest.mark.parametrize("mid",[4,8])
def test_stage_counts_and_disjointness(mid):
    plans={stage:design(stage,mid) for stage in COUNTS}
    grid=pickup_design()
    distinct(plans,grid)
    assert grid["count"]==72 and len(grid["scenes"])==24
    for stage,sessions in plans.items():
        assert sum(len(session["jobs"]) for session in sessions)==COUNTS[stage]
        for session in sessions:
            assert len({tuple(job["reset_jitter"]) for job in session["jobs"]})==1
            positions={j["setting"]:(j["negative_guide_abs_mm"],j["positive_guide_abs_mm"])
                       for j in session["jobs"]}
            assert positions=={"OI":(35,24),"IO":(24,35)}


def test_smoke_fixed_selection_and_blocking():
    rows=[dict(setting=setting,grasp_offset_mm=hold,lifted=True,arrived=True,readable=True,
               label="seated" if setting=="IO" and hold in (4,8) else "missed",
               top_y={-34:444,4:371,8:364,32:340}[hold])
          for setting,hold in product(("OI","IO"),(-34,4,8,32))]
    gate=smoke_gate(rows)
    assert gate["passed"] and gate["mid_hold_mm"]==8
    rows[0]["top_y"]=439
    gate=smoke_gate(rows)
    assert not gate["passed"] and gate["mid_hold_mm"] is None
