import copy
import pytest
from training.revision_v21.carry_transfer import schedule, summary
from training.revision_v21.carry_specificity import compare


def panel():
    return [dict(**row,matched=True,error_mm=3. if row["variant"]=="parent" else .5,
                 Y=row["variant"]=="conditioned") for row in schedule(123,set())]


def test_out_of_practice_schedule_and_parents():
    p=panel()
    assert len(set(r["group"] for r in p))==6
    assert len(set(r["match"] for r in p))==12
    assert len(set(r["slot"] for r in p))==24
    assert all(r["gap"]==4 and r["goal"]==[0,13] and r["role"]=="carry_transfer" for r in p)
    with pytest.raises(ValueError):
        schedule(123,{tuple(p[0]["jitter"])})


def test_credit_and_forecast_support_are_distinct():
    p=panel()
    a=summary(p,"Y")
    assert a["both_racks"]==6 and a["gains"]==a["matched"]==a["stable"]==12
    assert set(a["reduction_by_parent"].values())=={2.5}
    p[0]["matched"]=False
    p[2]["Y"]=None
    del p[4]["error_mm"]
    a=summary(p,"Y")
    assert a["matched"]==11 and a["gains"]==a["stable"]==10 and a["both_racks"]==5
    assert sum(x["unknown"] for x in a["arms"].values())==1


def test_broken_pair_refused():
    p=panel()
    with pytest.raises(ValueError):
        summary(p[:-1],"Y")
    p[0]=copy.deepcopy(p[1])
    with pytest.raises(ValueError):
        summary(p,"Y")


def test_swaps_change_one_factor_and_average_after_absolute():
    rows=[]
    for g in range(3):
        for rack in ("IO","OI"):
            for mode in ("free","flat2"):
                y=100*(rack=="IO")+10*(mode=="free")+g
                rows.append(dict(group=g,layout=rack,mode=mode,slot=str(len(rows)),
                                 observation=dict(target_mm=y,pred=y,mean=0.)))
    results=compare(rows)
    assert results["all"]["mae_mm"]["own"]==0
    assert results["all"]["mae_mm"]["opposite"]==10
    assert results["all"]["mae_mm"]["other"]==pytest.approx(4/3)
    assert all(r["donors"]==2 for r in results["rows"])
    rows[0]["observation"]=None
    assert compare(rows)["all"]["n"]==10
