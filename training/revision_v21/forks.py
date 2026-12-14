"""One-shot, sensor-only selection over immutable competing repairs.

The transaction is storage and permission infrastructure. It does not certify
a fitter or an execution backend. A failed transaction is charged forever.
"""
from dataclasses import dataclass,asdict
from collections import defaultdict
from contextlib import contextmanager
import os
import fcntl
from pathlib import Path
from training.revision_v2.contracts import check,digest,load,publish,serial
from .compatibility import Snapshot,STUDIES,validate
from .admission import Admission,assess


@dataclass(frozen=True,slots=True)
class Score:
    role: str
    group: str
    slot: str
    match: str
    partition: str
    arm: str
    model: str
    authority: str
    sensor_y: bool | None
    cost: int=1

    def __post_init__(self):
        check(self.role in ("SELECT","VERIFY") and self.partition in ("new","protected") and
              self.cost==1 and type(self.sensor_y) in (bool,type(None)),"Unapproved evidence")


def paired(rows,role,models,n_new,n_protected):
    check(n_new>0 and n_protected>0 and len(rows)==(n_new+n_protected)*len(models),
          "Incomplete comparison")
    check(len({r.slot for r in rows})==len(rows) and len({r.authority for r in rows})==1,"Unequal permission")
    by=defaultdict(dict)
    for r in rows:
        check(type(r) is Score and r.role==role and r.model==models[r.arm],"Wrong role or candidate")
        key=r.partition,r.group,r.match
        check(r.arm not in by[key],"Duplicate branch")
        by[key][r.arm]=r.sensor_y
    check(all(set(v)==set(models) for v in by.values()),"Unmatched or missing fork")
    check(sum(k[0]=="new" for k in by)==n_new and len({k[1] for k in by})==len(by),"Dependent draws")
    stats={}
    for arm in models:
        d={}
        for part in ("new","protected"):
            values=[(v["KEEP"],v[arm]) for k,v in by.items() if k[0]==part]
            d[part]=dict(n=len(values),gains=values.count((False,True)),losses=values.count((True,False)),
                         unknown=sum(None in pair for pair in values),
                         difference=sum(int(b is True)-int(a is True) for a,b in values)/len(values))
        stats[arm]=d
    return stats


def winner(results,minimum_gain):
    check(minimum_gain>=0 and "KEEP" in results,"Invalid selection rule")
    def accepted(r):
        return (r["new"]["difference"]>minimum_gain and r["protected"]["losses"]==0 and
                r["protected"]["unknown"]==0 and r["new"]["unknown"]==0)
    candidates=sorted((k for k in results if k!="KEEP" and accepted(results[k])),
                      key=lambda k:(-results[k]["new"]["difference"],k))
    if not candidates:
        return "KEEP"
    if len(candidates)>1 and results[candidates[0]]["new"]["difference"]==results[candidates[1]]["new"]["difference"]:
        return "KEEP"
    return candidates[0]


def durable(path,value):
    publish(path,value)
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Round:
    """Immutable prepare/select/verify receipts. Only a final commit publishes a new root."""
    def __init__(self,folder):
        self.path=Path(folder)

    @contextmanager
    def lock(self):
        with (self.path/"lock").open("a") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            yield

    def start(self,study,parent,children,dependencies,excluded,minimum_gain,budgets,*,admission=None):
        check(study in STUDIES and set(children)==set(STUDIES[study]),"Omitted competitor")
        for k,v in children.items():
            validate(study,k,parent,v,dependencies[k])
        check(set(budgets)=={"SELECT","VERIFY"} and all(len(v)==2 and min(v)>0 for v in budgets.values()),
             "Invalid manifest")
        check(0<=minimum_gain<1 and len(set(excluded))==len(excluded),"Invalid admission rule")
        if admission is not None:
            check(type(admission) is Admission,"Invalid rule")
            admission.validate(STUDIES[study])
        self.path.mkdir(exist_ok=False,parents=True)
        durable(self.path/"parent.json",dict(parent=parent.identity,study=study,
                candidates={k:v.identity for k,v in children.items()},excluded=sorted(excluded),
                threshold=minimum_gain,budgets=budgets,dependencies=dependencies,
                order=list(STUDIES[study]),storage_test_only=admission is None,
                admission=asdict(admission) if admission is not None else None,
                bundles={k:dict(v.entries) for k,v in children.items()}))

    def current(self):
        initial=load(self.path/"parent.json")
        final=self.path/"committed.json"
        if not final.exists():
            return initial["parent"]
        proof=load(final)
        check(proof["parent"]==digest(self.path/"parent.json") and
              proof["verify"]==digest(self.path/"VERIFY-result.json") and
              proof["select"]==digest(self.path/"SELECT-result.json"),"Detached commit")
        verified=load(self.path/"VERIFY-result.json")
        check(verified["decision"]==proof["winner"]==load(self.path/"SELECT-result.json")["decision"]
              and proof["winner"]!="KEEP","Unverified challenger")
        return initial["candidates"][proof["winner"]]

    def reserve(self,role,slots):
        # Publish charge before dispatch. The trial identities and cardinalities
        # are fixed even if the executor dies in the middle of this panel.
        with self.lock():
            d=load(self.path/"parent.json")
            check(role in ("SELECT","VERIFY") and not (self.path/"rollback.json").exists(),"Round closed")
            arms=d["candidates"]
            prior=set(d["excluded"])
            prior_slots=set()
            if role=="VERIFY":
                chosen=load(self.path/"SELECT-result.json")["decision"]
                check(chosen!="KEEP","No verification budget for a tie")
                arms={k:arms[k] for k in ("KEEP",chosen)}
                used=load(self.path/"SELECT-charged.json")["rows"]
                prior.update(x["group"] for x in used)
                prior_slots.update(x["slot"] for x in used)
            check(all(r.sensor_y is None and r.group not in prior and r.slot not in prior_slots for r in slots),
                  "Pre-graded or reused evidence")
            paired(slots,role,arms,*d["budgets"][role])
            durable(self.path/(role+"-charged.json"),dict(models=arms,rows=[asdict(r) for r in slots],
                  parent=digest(self.path/"parent.json")))

    def close(self,role,rows):
        with self.lock():
            check(role in ("SELECT","VERIFY") and not (self.path/"rollback.json").exists(),"Round closed")
            d=load(self.path/"parent.json")
            manifest=self.path/(role+"-charged.json")
            start=load(manifest)
            check(start["parent"]==digest(self.path/"parent.json") and
                  start["rows"]==[dict(asdict(r),sensor_y=None) for r in rows],"Allocation changed")
            stats=paired(rows,role,start["models"],*d["budgets"][role])
            bounds=None
            if d["storage_test_only"]:
                choice=winner(stats,d["threshold"])
            else:
                choice,bounds=assess(rows,d,role)
            path=self.path/(role+"-result.json")
            durable(path,dict(cost=digest(manifest),decision=choice,statistics=stats,bounds=bounds,
                             rows=[asdict(r) for r in rows]))
            if choice=="KEEP":
                durable(self.path/"rollback.json",dict(reason="insufficient_or_harmful",result=digest(path)))
            elif role=="VERIFY":
                check(choice==load(self.path/"SELECT-result.json")["decision"],"No runner-up")
                durable(self.path/"committed.json",dict(winner=choice,verify=digest(path),
                        select=digest(self.path/"SELECT-result.json"),parent=digest(self.path/"parent.json")))
            return choice

    def interrupt(self):
        with self.lock():
            check(not (self.path/"committed.json").exists(),"Already committed")
            charged=[digest(p) for p in sorted(self.path.glob("*-charged.json"))]
            durable(self.path/"rollback.json",dict(reason="interruption",charges=charged))
