from dataclasses import replace
import pytest
from training.revision_v226.planner import Backup, Offer, Option, Prospect, Transition, audit
from training.revision_v22.contracts import digest


def test_sensitivity_and_invariance():
    a = audit()
    assert a["direct_invariant"] and a["high_values"] == pytest.approx([0.855, 0.60])
    assert a["low_values"] == pytest.approx([0.405, 0.6])


def test_branch_and_truncation():
    p = Prospect((1.0,), ((0.6, 0.5),))
    end = Offer(Option("PLACE"), Transition(4, (0.4, 0.3, 0.3), p, leaf=0.2))
    root = Offer(Option("CARRY"), Transition(3, (0.1, 0.2, 0.7), p, (end,)))
    net = Backup(leaf_calibration=digest(b"test"))
    run = lambda t: net.rank((root,), t)[2][0].value
    assert run(9) == pytest.approx(0.2 * 0.3 + 0.7 * (0.3 * 0.3 + 0.3 * 0.2))
    assert run(7) == pytest.approx(0.2 * 0.3 + 0.7 * 0.3 * 0.3)
    assert run(2) == 0.0
    with pytest.raises(ValueError):
        Backup().rank((root,), 12)
    with pytest.raises(ValueError):
        net.rank((end,), 12)
    with pytest.raises(ValueError):
        replace(end.transition, branch=(0.3, 0.7, 0.8))


def test_endpoint_and_masks():
    with pytest.raises(ValueError):
        Prospect((1.0,), ((1.0, 1.0, 1.0),)).value(2)
    assert Prospect((1.0,), ((0.65,),), 1).value(2) == 0.65
    assert Backup().rank((Offer(Option("PLACE"), None, "unsupported"),), 20)[:2] == (
        None,
        "ABSTAIN",
    )
    with pytest.raises(ValueError):
        Prospect((1.0, 0.1), ((0.5, 0.5), (0.2, 0.3)))
