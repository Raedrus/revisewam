from dataclasses import replace
import pytest
from training.revision_v2.final_audit import (Design,Committed,Terminal,audit_once,validate,
                                                Opportunity,retrospective)


def study():
    arms=("model","fixed","retrieval")
    d=Design("B",arms[1:],"model","draw",2,.05,1000,18,.01,.05,"power","roster",
             tuple((k,"frozen-"+k) for k in arms))
    rows=[]
    grades=[]
    roster={}
    for g,p in (("n1",False),("n2",False),("p1",True),("p2",True)):
        for i,k in enumerate(arms):
            key=g+"-"+k
            row=Committed(key,g,"start",k,"frozen-"+k,"confirm",p,g,"actor","three-goal",
                         key+"-choice",key+"-trace",1,1,10,20)
            rows.append(row)
            roster[key]=(g,row.case,k,p)
            grades.append(Terminal(key,row.decision,row.attempt,"sealed",21,True,p or not i,True,True))
    return d,rows,roster,grades


def test_sealed_comparison(tmp_path):
    d,rows,roster,grades=study()
    def grade():
        assert (tmp_path/"opened.json").is_file()
        return grades
    a=audit_once(tmp_path,d,rows,roster,set(),grade)
    assert a["controls"]["fixed"]["independent_units"]==2
    assert all(r["meets_numerical_rule"] and r["paired_change"]==1 for r in a["controls"].values())
    with pytest.raises(FileExistsError):
        audit_once(tmp_path,d,rows,roster,set(),grade)


def test_fault_cannot_reopen(tmp_path):
    d,rows,roster,grades=study()
    with pytest.raises(ValueError):
        audit_once(tmp_path,d,rows,roster,set(),lambda:grades[:-1])
    with pytest.raises(FileExistsError):
        audit_once(tmp_path,d,rows,roster,set(),lambda:grades)
    assert not (tmp_path/"closed.json").exists()


def test_invalid_authority_and_reserved_drawing(tmp_path):
    d,rows,roster,grades=study()
    for field in (dict(actor="teacher"),dict(version="new"),dict(issued=30),dict(initial="other"),
                  dict(role="select"),dict(charge=5)):
        with pytest.raises(ValueError):
            validate(d,[replace(rows[0],**field),*rows[1:]],roster,set())
    with pytest.raises(ValueError):
        validate(d,rows,roster,{"n1"})
    with pytest.raises(ValueError):
        replace(d,suite="C1",unit="draw")
    grades[0]=replace(grades[0],decision="other")
    with pytest.raises(ValueError):
        audit_once(tmp_path,d,rows,roster,set(),lambda:grades)


@pytest.mark.parametrize("failure",["loss","incomplete","assistance"])
def test_old_losses_and_missingness_block_release(tmp_path,failure):
    d,rows,roster,grades=study()
    if failure=="loss":
        grades[6]=replace(grades[6],physically_seated=False)
    if failure=="incomplete":
        grades[1]=replace(grades[1],complete_evidence=False)
    if failure=="assistance":
        grades[6]=replace(grades[6],unaided=False)
    a=audit_once(tmp_path,d,rows,roster,set(),lambda:grades)
    result=a["controls"]["fixed"]
    assert result["new"]["gain"]==2 and not result["meets_numerical_rule"]
    if failure=="incomplete":
        assert result["missing_pairs"]==1
    else:
        assert result["old_wins_lost"]==1 and result["protected_loss_fraction"]==.5


def test_longitudinal_delay_keeps_missed_alarms():
    records=[Opportunity("a",50,None,5,"SCORE","KEEP",{"KEEP":.5,"SCORE":.5},2),
             Opportunity("b",40,10,None,"KEEP","KEEP",{"KEEP":.3,"FORECAST":.7},3),
             Opportunity("c",80,20,27,"SCORE","SCORE",{"KEEP":.4,"SCORE":.6},7)]
    s=retrospective(records)
    assert s["clean_count"]==s["clean_false_alarms"]==1
    assert s["streams"][1]["missed_useful_change"] and s["streams"][1]["censored_at"]==30
    assert s["streams"][0]["keep_optimal"] and s["streams"][2]["delay"]==7
    with pytest.raises(ValueError):
        retrospective(records+[records[0]])

