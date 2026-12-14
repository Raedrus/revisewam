from training.revision_v21.screen import decide, counts
from training.revision_v21.roles import config, schedule, ROLES


def example():
    rows=[]
    for r in schedule(ROLES[1]):
        win=r["arm"] in ("P3","P4","P5") or r["goal"][0]!=-12
        data=dict(r,matched=True,raw_visual="s",status="withdrawn",premature_carry_open=0,
                  reasons={"W":{"reason":"clear" if win else "reclosed"}})
        data.update({k:True for k in "LCADO"})
        data.update(H=win,W=win,S=True if win else None,Y=win)
        rows.append(data)
    return rows


def test_comparison():
    rows=example()
    result=decide(rows,config()["screen"])
    assert result["candidate"]=="P3"
    assert result["contrasts"]["P3-P2"]["all"]["gain"]==8
    for r in rows:
        if r["arm"]!="P5":
            r.update(H=False,W=False,S=None,Y=False)
    assert decide(rows,config()["screen"])["candidate"] is None


def test_unknown_or_no_headroom():
    rows=example()
    for r in rows:
        if r["arm"] in ("P3","P4"):
            r.update(H=None,W=None,S=None,Y=None)
    assert decide(rows,config()["screen"])["candidate"] is None
    for r in rows:
        r.update(H=True,W=True,S=True,Y=True)
    assert decide(rows,config()["screen"])["candidate"] is None
