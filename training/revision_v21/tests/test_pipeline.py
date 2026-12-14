from copy import deepcopy
import pytest
from training.revision_v21.pipeline import choose,TARGETS,verdicts


def setup():
    return dict(candidate="P1",gates=dict(motor=True,controls=True,staged_IO=True,staged_OI=True,
                handoff_free=False,handoff_flat2=False,live_IO=False,live_OI=False))


def test_no_fabricated_qualification(tmp_path):
    d=verdicts(tmp_path)
    assert d["blocked"]==[] and len(d["pending"])==10 and not d["confirmation_permitted"]
    with pytest.raises(ValueError):
        choose(d,set())


def test_closed_optical_failure_allows_only_motion_diagnostic():
    d=setup()
    done=set()
    for expected,name in zip(TARGETS,("motion-probe","contrast-blinded","context-predictions","projection-locked")):
        assert choose(d,done)==expected
        done.add(name)
    assert choose(d,done) is None
    for name in ("live_IO","live_OI","staged_IO","staged_OI","motor","controls"):
        copy=deepcopy(d)
        copy["gates"][name]=None
        with pytest.raises(ValueError):
            choose(copy,set())
    d["gates"]["controls"]=False
    with pytest.raises(ValueError):
        choose(d,set())
