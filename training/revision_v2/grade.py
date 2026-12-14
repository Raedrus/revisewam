"""One-way post-seal evaluation. This module is never imported by a learning program."""
import argparse
from collections import Counter
from .contracts import REPORT,OUT,ROOT,HERE,check,load,digest,publish
from .evaluate import physical


def score(report):
    source=REPORT/report
    check(source.suffix==".json" and source.parent==REPORT,"Unknown input")
    raw=load(source)
    check(len(raw["rows"])==raw["metrics"]["attempts"],"Incomplete report")
    if raw["role"]=="actor_valid":
        check((OUT/"actor_selection.json").exists(),"Selection first")
    if raw["role"]=="actor_qualify":
        check((REPORT/"actor-screen.json").exists(),"Sensor screen first")
    if raw["role"]=="actor_rollin_fit":
        check((OUT/"manifests/validation.json").exists(),"Freeze variants first")
    rows=[]
    for r in raw["rows"]:
        slot=r["slot"]
        check(digest(OUT/"slots"/slot/"seal.json")==r["trial_seal"],"Changed trial")
        verdict=physical(slot)
        status=verdict["status"]
        hidden=OUT/"audit_only"/(slot+".json")
        rows.append(dict(slot=slot,terminal=digest(hidden) if hidden.exists() else None,
             visual=r["task"],status=status,success=verdict["success"],unaided=verdict["unaided"],
             checks=verdict.get("checks")))
    out=dict(closed=digest(source),evaluator=digest(HERE/"evaluate.py"),
             geometry=digest(ROOT/"training/fixture_seat_evaluation/terminal.py"),
             attempts=len(rows),visual=sum(x["visual"] is True for x in rows),
             physically_seated=sum(x["success"] for x in rows),unaided=sum(x["unaided"] for x in rows),
             differences=[x["slot"] for x in rows if x["visual"]!=x["unaided"]],
             status=dict(Counter(x["status"] for x in rows)),rows=rows)
    target=REPORT/"audit_only"/report
    if not target.exists():
        publish(target,out)
    check(load(target)==out,"Grade changed")
    print(report,{k:v for k,v in out.items() if k not in ("rows","geometry","evaluator","closed")})
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("reports",nargs="+")
    for report in ap.parse_args().reports:
        score(report)
