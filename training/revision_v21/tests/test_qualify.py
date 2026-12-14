from collections import Counter
import pytest
from training.revision_v2.contracts import load,SKILLS
from training.revision_v21.qualification_collect import PLAN,BASE,assignments,ROLES,donor_controls
from training.revision_v21.qualify import gates


def test_separate_qualification():
    rows=assignments(load(PLAN),load(BASE),set())
    groups=[{r["group"] for r in rows if r["role"]==s} for s in ROLES]
    assert list(map(len,groups))==[6,2,32]
    assert len(set.union(*groups))==40
    assert Counter(r["role"] for r in rows)==dict(zip(ROLES,(42,128,96)))
    assert {r["arm"] for r in rows if r["role"]==ROLES[0]}=={"selected"}
    assert {r["arm"] for r in rows if r["role"]==ROLES[1]}==set(load(BASE)["controls"]["arms"])
    assert len(donor_controls()["replay"])==4


def test_qualification_needs_motion_and_real_release():
    rows=assignments(load(PLAN),load(BASE),set())[:42]
    for r in rows:
        r.update(contact_mm=r["goal"][0],lift=True,arrival=True,opening=True,status="withdrawn",
                 withdrawal_mm=100.,visual="s",task=True,early=0,overrides=0,unsafe=0,max_ns=10,
                 **dict.fromkeys("LCADOHWSY",True))
    effects={l:dict(effects={s:dict(max=.002) for s in SKILLS}) for l in ("IO","OI")}
    assert gates(rows,effects)["passed"]
    assert not gates(rows,{})["passed"]
    with pytest.raises(ValueError):
        gates(rows[1:],effects)
    for r in rows[:14]:
        r.update(W=False,Y=False,task=False)
    g=gates(rows,effects)
    assert g["summary"]["screen"] and not g["individual"]["precision"] and not g["passed"]
