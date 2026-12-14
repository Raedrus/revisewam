from dataclasses import replace
import pytest
import torch
from training.revision_v21.successors import SuccessorPolicy,Consequences21,Place21,Belief,Evidence,Calibration
from training.revision_v21.router import Option,Attempt,decide
from training.revision_v21.planner import intents


def suite():
    a=Attempt(4)
    b=Belief(torch.zeros(64),(torch.zeros(1,4,32),torch.zeros(1,32)))
    c,p=Option("CARRY"),Option("PLACE")
    limits={o:Calibration(18,20,1.,7,0) for o in (c,p)}
    evidence=Evidence((5,4,3),(4,3,2))
    ensemble=[Consequences21().eval().requires_grad_(False) for _ in range(3)]
    place=Place21().eval().requires_grad_(False)
    for net in [*ensemble,place]:
        for v in net.parameters():
            v.zero_()
    model=SuccessorPolicy(ensemble,place,evidence,limits,intents(),2)
    return a,b,c,p,model


def test_value_backup_keeps_q_and_eligibility_separate():
    a,b,c,p,model=suite()
    # Zeroed weights give .5 CARRY survival and .5^3 at supported PLACE.
    def choose():
        return decide(b,a,[c,p],lambda b,o:model.support(b,o,a,4),
             lambda b,o:model.predict(b,o,a,4),model.value,"1"*64,"2"*64)
    d=choose()
    assert d.outcome=="PLACE" and d.scores==pytest.approx([.0625,.125])
    for m in model.models:
        m.direct[-1].bias.fill_(15)
        m.effect[-1].bias[65]=100.  # integrated PLACE logit has no effect on survival
    assert choose().scores==d.scores
    hot=Attempt(3,active=p,issued=(0,0,5),released=True)
    resume=Option("PLACE",resume=True)
    assert model.support(b,resume,hot,4)=="no_independent_calibration"
    model.limits[resume]=model.limits[p]
    assert model.predict(b,resume,hot,4)[0].seat==.25
    assert not hot.permits(c)
    model.limits.pop(p)
    assert choose().outcome=="ABSTAIN"


def test_cannot_use_an_unverified_head_or_entry():
    a,b,c,p,m=suite()
    for evidence,limit in ((Evidence((5,4,3),(4,3,3)),m.limits),
                           (m.evidence,{c:replace(m.limits[c],negatives=0)})):
        with pytest.raises(ValueError):
            SuccessorPolicy(m.models,m.place,evidence,limit,intents())
    with pytest.raises(ValueError):
        m.predict(b,Option("GRASP",(0,13)),a,4)
