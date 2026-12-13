import numpy as np
import pytest
from training.revision_io_prepick.metrics import (
    assignments, auc, closest, agreement, correction, compare, VIEWS, GEOMETRY, MODELS,
)
from training.revision_io_prepick.grade import project


def test_reset_unit():
    a = assignments([True]*4+[False]*7)
    assert a.shape == (330,11)
    assert len(np.unique(a,axis=0)) == 330
    assert np.all(a.sum(1) == 4)
    assert len(assignments([True]*3+[False]*5)) == 56


@pytest.mark.parametrize("x", [[1,1,1,1,1], [0,1,1,2,4], [3,0,5,2,4]])
def test_auc_by_pairs(x):
    z = assignments([False,True,True,False,False])
    values = auc(x,z)
    for labels,v in zip(z,values):
        a,b = np.array(x)[labels],np.array(x)[~labels]
        assert v == sum(float(i>j)+.5*float(i==j) for i in a for j in b)/(len(a)*len(b))


def test_ties_and_exclusion():
    d = np.zeros((5,5))
    c = closest(d,True)
    assert np.all(np.diag(c)==0)
    assert np.allclose(c.sum(1),1)
    y = np.array([1,1,0,0,0],bool)
    assert agreement(y[None],c@y)[0] == pytest.approx(.375)
    assert agreement(y[None],closest(d)@y)[0] == pytest.approx(.5)


def test_permutation_correction_matches_counts():
    x = np.array([[2,2,4,3,0,0],[6,0,2,2,6,1],[0,0,0,0,0,0]])
    raw, adj = correction(x)
    tables = np.array([[sum(row>=v) for v in row] for row in x])
    assert np.array_equal(raw,tables[:,0]/6)
    assert np.array_equal(adj,[sum(tables.min(0)<=t)/6 for t in tables[:,0]])
    assert (adj>=raw).all() and adj[-1] == 1


def test_fixed_family_and_no_signal():
    y = np.array([1,1,0,0,0],bool)
    views = {k:np.zeros((5,5)) for k in VIEWS}
    inputs = {k:np.zeros(5) for k in GEOMETRY+MODELS}
    rows = compare(views,inputs,y,(views,y))
    assert len(rows)==24 and all(r["p"] == r["adjusted"] == 1 for r in rows)
    assert len(compare(views,inputs,y))==15


def test_no_reversal_of_model_margin():
    y = np.array([1,1,0,0,0],bool)
    views = {k:np.abs(np.subtract.outer(y.astype(int),y.astype(int))) for k in VIEWS}
    inputs = {k:-y.astype(int) for k in GEOMETRY+MODELS}
    rows = {r["feature"]:r for r in compare(views,inputs,y)}
    assert rows["dino"]["value"] == rows["dino"]["within_balanced"] == 1
    assert rows["x_mm"]["value"] == .5 and rows["x_mm"]["signed_auc"] == 0
    assert rows["revised"]["value"] == 0 and rows["revised"]["p"] == 1


def test_sole_only_and_full_accounting():
    menu = [[12],[32],[12,32],[],[12],[32],[32]]
    slots = list(range(len(menu)))
    record = dict(scalars={k:0 for k in GEOMETRY+MODELS},
                  choices={k:dict(margins=[0]*3,picks=[32]*3) for k in MODELS})
    packet = dict(ids=slots[::-1], records={i:record for i in slots})
    allrows, indices, y, _, stats = project(list(enumerate(menu)), packet)
    assert len(allrows)==7 and indices==[6,5,2,1,0]
    assert y.tolist()==[True,False,True,False,False]
    assert stats["v3"][0]["full"] == 4 and stats["v3"][0]["sole"] == 3
