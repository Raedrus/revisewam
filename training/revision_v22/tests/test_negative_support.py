from training.revision_v22 import negative_support as n
from training.revision_v22.lip_launch import missing


def test_disjoint_whole_parent_crossing_and_matched_control():
    assert not missing(n)
    examples=[(None,i,None,t) for i in range(4) for t in (2,None)]
    assert n.partitions(examples,1,False)==[[0,1],[4,5],[6,7]]
    assert n.partitions(examples,1,True)==[[0],[4],[6]]


def test_positive_and_specificity_screens_both_apply():
    err=dict(measured=dict(absolute_p90=.3),command=dict(absolute_p90=.01))
    timing=dict(representation_study=True)
    good=dict(exact=13,early=2,missed=3,spurious=1,quiet=12,nll=.5)
    base=dict(good,spurious=4)
    d=dict(positive=base,complete=good)
    prior=dict(measured=base,complete=good)
    assert n.screen(err,timing,d,d,prior)['representation_study']
    assert not n.screen(err,timing,dict(d,positive=good),d,prior)['representation_study']
    assert not n.screen(err,timing,d,d,dict(prior,complete=dict(good,nll=.9)))['representation_study']
