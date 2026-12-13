"""Predeclared tests on paired choices, never on isolated model predictions."""
from .protocol import require,CORE,EXPERTS,PROTECT,FIXED


def checks(rows):
    require(len(rows)==48 and {(x["draw"],x["regime"]) for x in rows}==
            {(i,k) for i in range(1,9) for k in CORE},"Missing condition")
    def contrast(a,b):
        return [sum(r[a]-r[b] for r in rows if r["draw"]==i) for i in range(1,9)]
    d=contrast("selector","v3")
    switches={}
    for regime,first,last in (("IO_16",32,12),("OI_16",12,-12)):
        group=[x for x in rows if x["regime"]==regime]
        switches[regime]=[x["draw"] for x in group if x["before"]==first and x["chosen"]==last
                          and x["selector"]>x["v3"]]
    protected=[x for x in rows if x["regime"] in PROTECT]
    losses=sum(x["loss"] for x in protected)
    saved=sum(x["saved"] for x in protected)
    useful=sum(d)>=8 and sum(v>0 for v in d)>=5 and all(sum(contrast("selector",k))>0 for k in FIXED)
    preserve=losses==0
    both=all(len(v)>=2 and sum(x["selector"]-x["v3"] for x in rows if x["regime"]==r)>0
             for r,v in switches.items())
    strictly=lambda alternatives:all(sum(contrast("selector",k))>0 for k in alternatives)
    better=strictly(("support_retrieval","support_G"))
    captures=exclusive(rows)
    flags=dict(utility=useful,preservation=preserve,avoided_loss=saved>0,transfer=both,
        useful=useful and preserve and saved>0 and both,beats_unconditional=strictly(EXPERTS[1:]),
        beats_support=better,three_way=better and all(len(captures[k]["taken"])>=2 for k in EXPERTS))
    return dict(gates=flags,beneficial=switches,net=d,protected_losses=losses,saved=saved,exclusive=captures)


def exclusive(rows):
    report={}
    for arm in EXPERTS:
        valid=[r for r in rows if all(r[arm]>r[k] for k in EXPERTS if k!=arm)]
        report[arm]=dict(available=sorted({r["draw"] for r in valid}),
                         taken=sorted({r["draw"] for r in valid if r["route"]==arm}))
    return report
