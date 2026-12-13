"""Supplemental release checks on synthetic inputs only."""
import numpy as np
import pytest
from training.revision_confirmation.close import verdict
from training.revision_confirmation.integrity import weights
from training.revision_confirmation import release
from training.revision_adaptation.adapters import neighbors


@pytest.mark.parametrize("dist", [
    [0,1,2,3], [1,2,2,2], [1,1,1,1,1], [1,2,3,3,4], [3,3,2,1,3,3],
])
def test_sorted_weights(dist):
    keys = np.array(dist,dtype=float)[:,None]
    ys = np.arange(4*len(dist)).reshape(-1,4)
    expected,ids = neighbors(np.zeros(1),keys,ys)
    w = weights(np.square(dist))
    assert np.allclose(w @ ys,expected,atol=1e-12,rtol=0)
    assert list(np.flatnonzero(w)) == [i for i,_,_ in ids]
    assert np.array_equal(w,weights(np.square(dist[::-1]))[::-1])


def receipts(allow):
    gates = {k:True for k in range(8)}
    gates[2] = allow
    s = dict(attempts=1944,gates=gates.copy(),statistical_and_engineering_pass=allow)
    a = {"terminal_checks":1944,"exact":True,"event_checks":44712,"totals":483,
         "gates":gates.copy(),"pass":allow}
    i = {"cross_role_overlap":0,"raw_score_vectors":1296,"donor_sets":5832,"pass":True}
    b = dict(exact=True,original_scores=1944,retrospective_scores=5832,retrospective_menus=1944)
    return s,a,i,b


@pytest.mark.parametrize("passed",[False,True])
def test_consensus(passed):
    records = receipts(passed)
    assert verdict(*records) is passed
    records[1]["gates"][2] = not passed
    with pytest.raises(ValueError):
        verdict(*records)


@pytest.mark.parametrize("index,field", [(0,"attempts"),(1,"terminal_checks"),(1,"totals"),
                                          (2,"raw_score_vectors"),(2,"pass"),(3,"original_scores")])
def test_missing_evidence(index,field):
    records = receipts(True)
    records[index][field] = 0
    with pytest.raises(ValueError):
        verdict(*records)


def test_preclosure_rollback(tmp_path,monkeypatch):
    monkeypatch.setattr(release,"RUN",tmp_path)
    assert release.default_mode()=="v3"
    (tmp_path/"closed.json").write_text('{"promoted": false}')
    assert release.default_mode()=="v3"
    (tmp_path/"closed.json").write_text('{"promoted": true}')
    with pytest.raises(KeyError):
        release.default_mode()
