from training.revision_v22 import refusal_probe as p
from training.revision_v22.lip_launch import missing
import pytest


def test_only_disjoint_response_panel():
    assert not missing(p)
    assert p.HERE/'refusal_probe.py' not in p.roll.motor.runtime_files()
    rows=p.assign(p.load(p.PLAN))
    assert len(rows)==24 and all(r['role']=='intervention_test' for r in rows)
    data=[dict(r,rack=r['layout'],requested=True,opened=r['condition']=='ordinary',held=r['condition']=='refusal',
           retreat_mm=20.,finished=True,calls=2,written=2,place=2,status='withdrawn') for r in rows]
    assert p.summary(data)['warrants_disjoint_practice']
    one=data[0]['group']
    assert not p.summary([dict(r,held=False) if r['group']==one else r for r in data])['warrants_disjoint_practice']
    assert not p.summary([dict(r,retreat_mm=19.9) for r in data])['warrants_disjoint_practice']
    with pytest.raises(ValueError):p.summary(data[1:])
