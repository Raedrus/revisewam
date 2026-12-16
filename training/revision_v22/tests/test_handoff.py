import numpy as np
import pytest
from training.revision_v22.handoff import calibration,assess,candidate


def test_grouped_calibration_and_visibility(monkeypatch):
    monkeypatch.setattr('training.revision_v22.handoff.gate',lambda q,d:True)
    monkeypatch.setattr('training.revision_v22.handoff.location',lambda q,p:abs(p[0]))
    rows=[]
    for i in range(4):
        for e in (.1,.5):
            rows.append(dict(role='hand_cal',parent=i,
                candidate=dict(visibility='housing',center=[0,0,0]),
                reference=dict(centre_mm=[e,0,0])))
    a=calibration(rows)
    assert not a['clear']['eligible'] and a['housing']['radius']==1.
    assert not calibration(rows[:-2])['housing']['eligible']
    for d,expected in [(9.,True),(10.,None),(11.01,False)]:
        evidence=dict(center=[d,0,0],visibility='housing',parameters=[d,0,0,0,0,0,1.,1.])
        assert assess(evidence,[None],a)['admit'] is expected
    rows[0]['role']='SELECT'
    with pytest.raises(ValueError):
        calibration(rows)
