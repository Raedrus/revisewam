"""Dedicated initial training export. The interface deliberately takes no role or path."""
from collections import Counter
import numpy as np
from training.revision_v2.contracts import check,digest,load
from .contracts import HERE,REPORT,once
from .inspector_collect import ALLOC,STORE,ROLES,LEDGER,FREEZE,folder
from .inspector_teacher import disjoint,object_measure
from .journal import verify_authority,consumed

TARGETS=STORE/"initial.json"
FIT_EXPORT=REPORT/"inspector-matched-eligibility.json"


def authorize(rows,tokens):
    selected=[r for r in rows if r["role"]=="inspector_fit"]
    other=[r for r in rows if r["role"]!="inspector_fit"]
    disjoint(selected,other)
    check(len(selected)==len(tokens)==len({r["slot"] for r in selected})==192 and
          {r["slot"] for r in selected}=={r["id"] for r in tokens},"Foreign reviewer trial")
    groups=Counter(r["group"] for r in selected)
    check(len(groups)==32 and set(groups.values())=={6},"Split or incomplete sibling groups")
    return {r["slot"]:r for r in selected}


def export():
    check(not FREEZE.exists() and not any((REPORT/(k+"-authority.json")).exists() for k in ROLES[1:]),
          "Initial learning already closed")
    verify_authority(ALLOC,digest(REPORT/(ALLOC+"-authority.json")))
    enrollment=STORE/"inspector_fit.json"
    src=load(enrollment)
    ctx=verify_authority("inspector_fit",src["authority"])
    check(ctx["role"]=="inspector_fit","Wrong authority")
    selected=authorize(load(LEDGER)["rows"],src["items"])
    check(not any(folder(r).exists() for r in load(LEDGER)["rows"] if r["role"]!=ROLES[0]),"Assessment began")
    out=[]
    receipts=[]
    counts=Counter()
    for tok in src["items"]:
        i=tok["id"]
        r=selected[i]
        d=folder(r)
        check(consumed(d,r,src["authority"]) and digest(d/"seal.json")==tok["seal"],"Unbound fit packet")
        p=STORE/"audit_only"/(i+".json")
        a=load(p)
        check(a["seal"]==tok["seal"] and np.array_equal(a["q"],load(d/"encoders.json")),"Detached instrument")
        g=object_measure(a)
        y="s" if g["seat"] else "m"
        counts[y]+=1
        counts["slight"]+=int(g["slight"])
        counts["arm_clear"]+=int(g["clear"])
        # Opaque group only for within-pose differences. No pose, layout, shim,
        # sensor encoder values or metadata in the targets.
        out.append(dict(**tok,group=r["group"],target=y,mm=g["mm"]))
        receipts.append(dict(**tok,grade=digest(p)))
    once(TARGETS,dict(enrollment=digest(enrollment),rows=out))
    once(FIT_EXPORT,dict(enrollment=digest(enrollment),targets=digest(TARGETS),
         source=digest(HERE/"inspector_matched_teacher.py"),counts=dict(counts),receipts=receipts))
    print(dict(counts))


if __name__=="__main__":
    export()
