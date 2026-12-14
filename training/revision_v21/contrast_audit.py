"""Scoring-only read after the sensor reference and headroom decision close."""
from collections import Counter
from training.revision_v2.contracts import load,digest,check
from .contracts import REPORT,HERE,once
from .contrast_collect import ROLE
from .contrast_analysis import RESULT
from .journal import verify_authority
from .audit import grade,summary


def run():
    d=load(RESULT)
    key=digest(RESULT)
    ctx=verify_authority(ROLE,d["authority"])
    check(ctx["n"]==len(d["rows"])==len({r["slot"] for r in d["rows"]}),"Incomplete probe")
    rows=[]
    for r in d["rows"]:
        audit=grade(r["slot"],r["seal"])
        rows.append(dict(**{k:r[k] for k in ("slot","layout","group","mode","goal","match","Y","W","S")},**audit))
    stats={}
    for mode in ("free","flat2"):
        for layout in ("IO","OI"):
            sub=[r for r in rows if (r["layout"],r["mode"])==(layout,mode)]
            stats[mode+"-"+layout]=dict(**summary(sub),by_offset={str(x):summary([r for r in sub if
                      r["goal"][0]==x]) for x in (-12,0,12,32)},misses_when_clear=sum(
                    r["W"] is True and not r["success"] for r in sub))
    check(key==digest(RESULT),"Changed decision")
    once(REPORT/"contrast-external.json",dict(sensor=key,reader=digest(HERE/"contrast_audit.py"),
       summary=summary(rows),families=stats,rows=rows))
    print(summary(rows))


if __name__=="__main__":
    run()
