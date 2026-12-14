from dataclasses import replace
import pytest
import torch
from training.revision_v21.discovery import Block,build,update,freeze,evaluate,redundancy,pairs
from training.revision_v21.pools import Lineage,Hand,Placement
from training.revision_v21.fit_place import Evidence
from training.revision_v21.relabel import fingerprint
from training.revision_v21.events import EventRecord21,Event
from training.revision_v21.tests.test_place import data,Place21


def block(offset=0):
    h,v,f=data()
    evidence=Placement(Hand(*h),*v,f)
    records=tuple(Lineage(str(i),f"g{i}","B_new_valid" if offset else "B_new_fit",
                  1,2,f"{i:064x}") for i in range(offset,offset+4))
    events=[]
    for o,w,s in ((False,None,None),(True,False,None),(True,True,False),(True,True,True)):
        e=[Event(a,1,"synthetic") for a in (True,True,True,o,o,w,w,s,bool(s))]
        events.append(EventRecord21(*e,"u",1,()))
    return Block(records,evidence,tuple(events))


def test_control_gradient_freeze_and_provenance():
    fit,test=block(),block(10)
    m=Place21().eval().requires_grad_(False)
    before=fingerprint(m)
    full,control=[build(m,k,2123).train() for k in (False,True)]
    assert fingerprint(full.extra)==fingerprint(control.extra)
    e=Evidence.from_fit(fit.labels())
    for q in (full,control):
        opt=torch.optim.AdamW([p for p in q.parameters() if p.requires_grad])
        with pytest.raises(ValueError):
            update(q,opt,test,e,())
        with pytest.raises(ValueError):
            update(q,opt,fit,e,((0,1),))
        info=update(q,opt,fit,e,())
        assert info["coeff_gradient"]>0
        assert update(q,opt,fit,e,())["extra_gradient"]>0
        assert fingerprint(q.base)==before
    seals=[freeze(q,fit) for q in (full,control)]
    result=evaluate(full,control,seals,fit,test)
    assert result["versus_width"]["seating"]["known"]==2
    assert result["versus_old"]["joint"]["denominator"]==4
    with pytest.raises(ValueError):
        evaluate(full,control,seals,fit,replace(test,records=tuple(replace(a,parent=b.parent)
                                  for a,b in zip(test.records,fit.records))))
    with torch.no_grad():
        next(control.coeff.parameters()).add_(1.)
    with pytest.raises(ValueError):
        evaluate(full,control,seals,fit,test)


def test_fit_folds_and_constant_output():
    f=block()
    d=redundancy(torch.ones(4,8),f.records)
    assert d["fraction_explained"] is None and len(set(d["folds"].values()))==4
    with pytest.raises(ValueError):
        redundancy(torch.ones(4,8),block(10).records)
    with pytest.raises(ValueError):
        pairs(f,[],{})
