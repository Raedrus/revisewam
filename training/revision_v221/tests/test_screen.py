import numpy as np
import pytest
from sim.revisewam_v221.candidate_a import geometry
from training.revision_v221 import screen as s
from training.revision_v2.evaluate import envelope
from training.fixture_seat_evaluation.terminal import score_terminal


def test_clear_column_and_same_seat():
    for layout in ('IO','OI'):
        parts=geometry(layout)
        assert len(parts)==4
        for name,(dims,center) in parts.items():
            low,high=np.array(center)-np.array(dims)/2,np.array(center)+np.array(dims)/2
            assert high[1]<=.09900001 and low[1]>=.076
            assert abs(high[2]-.066)<1e-8 and np.all(low<high)
            if name.endswith('Bar'):assert abs(low[2]-.05)<1e-8
        assert np.sign(parts['OpportunityWingBar'][1][0]-.34)==(-1 if layout=='IO' else 1)
    with pytest.raises(ValueError):geometry('unassigned')


def test_terminal_unchanged_column():
    # Construct analytic cases for scorer validation, never fed to an actor.
    bounds={'Seat':[[.292,.1005,.007],[.388,.1295,.009]],
            'EndStopFar':[[.289,.100,.007],[.293,.130,.015]],
            'EndStopNear':[[.387,.100,.007],[.391,.130,.015]]}
    for side,x in [('Near',.375),('Far',.316)]:
        for flank,y in [('L',.0985),('R',.1315)]:
            bounds['Guide'+side+flank]=[[x-.0075,y-.0025,.007],[x+.0075,y+.0025,.018]]
    def grade(z=.015,x=.34,tip=.1,v=0.,quat=(1.,0.,0.,0.)):
        return score_terminal([x,.115,z,*quat,v,0.,0.,0.,0.,0.],envelope(bounds),
                              tip_z_m=tip,finger_gap_m=.055)['success']
    assert grade()
    assert not any([grade(.017),grade(x=.35),grade(tip=.07),grade(v=.02),grade(quat=(0.,0.,0.,1.))])


def test_population_and_reject_substitution():
    cfg=s.load(s.PLAN)
    rows=s.assign(cfg)
    assert len(rows)==112 and len({r['group'] for r in rows})==4
    assert len({x for pair in s.film(rows) for x in pair})==14
    for menu in {r['match'] for r in rows}:
        assert {(tuple(r['goal']),r['repeat']) for r in rows if r['match']==menu}=={
            (a,i) for a in s.opportunity.SEVEN for i in range(2)}
    with pytest.raises(ValueError):s.assign(dict(cfg,training=True))
    with pytest.raises(ValueError):s.assign(dict(cfg,intents=cfg['intents'][:-1]))
