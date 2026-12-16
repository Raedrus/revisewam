from collections import Counter
import numpy as np
from training.revision_v22.response_score import contrasts
from training.revision_v22.response import jobs
from training.revision_v22.calibrate import validate
from training.revision_v22.contracts import load,REPORT


def test_practice_and_optics_disjoint():
    practice=jobs()
    calibration=validate()
    assert len(practice)==120 and len(calibration)==56
    exposure={tuple(r['jitter']) for r in practice}
    assert len(exposure)==12 and not exposure & {tuple(r['jitter']) for r in calibration}
    assert tuple(load(REPORT/'wiring-authority.json')['schedule']['jitter']) not in exposure
    groups=Counter((r['group'],tuple(r['goal'])) for r in practice)
    assert len(groups)==24 and set(groups.values())=={5}


def test_direction_gate_counts_missing_pairs():
    records=[]
    for k in range(12):
        for sign in (-1,1):
            row=dict(match=k,group=k,extra=[0,sign*4],goal=[12,13],mode=('free' if k%2 else 'flat2'))
            item=dict(extra=[0,sign*4],arrival=dict(hand=[0,2*sign],tab=[0,3*sign]))
            records.append((row,item))
    full=contrasts(records,1)
    assert full['eligible'] and full['median_hand']==.5 and full['median_tab']==.75
    for r,d in records[:10]:
        d['arrival']=None
    d=contrasts(records,1)
    assert not d['eligible'] and d['issued_pairs']==12 and d['measured']==7
