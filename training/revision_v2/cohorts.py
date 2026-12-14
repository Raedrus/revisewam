"""Independent extension ledgers. A parent reset and all children share a role."""
from collections import defaultdict
from pathlib import Path
import random
from .contracts import (OUT,HERE,ROOT,REPORT,check,digest,publish,serial,load,verify,PickupV2)
from .registry import MANIFEST,historical,scheduled,preflight


def tag(*parts):
    return digest(serial(parts))[:20]


def path(name):
    check(Path(name).name==name and name.isidentifier(),"Bad ledger name")
    return OUT/"cohorts"/name/"schedule.json"


def receipt(ledger,record):
    if not ledger.exists():
        publish(ledger,record)
    check(load(ledger)==record,"Attempted replacement")


def locked(name):
    p=path(name)
    check(p.with_suffix(".sha256").read_text()==digest(p),"Registry integrity")
    data=load(p)
    check(data["base"]==digest(MANIFEST),"Acquisition lineage")
    verify(ROOT,data["inputs"])
    return data


def ownership(rows):
    parent={}
    used=set()
    reverse={}
    for r in rows:
        key=tuple(r["jitter"])
        k=(r["group"],r["role"])
        check(r["slot"] not in used and len(key)==3 and all(abs(x)<=b for x,b in zip(key,(2,3,4))),
              "Invalid or duplicate attempt")
        check(parent.setdefault(key,k)==k and reverse.setdefault(k,key)==key,"Role leakage")
        used.add(r["slot"])
        PickupV2(*r["goal"])
    return set(parent)


class Register:
    def __init__(self,name,seed):
        self.name=name
        self.rng=random.Random(seed)
        self.rows=[]
        self.past=scheduled()
        for p in (OUT/"cohorts").glob("*/schedule.json"):
            if p!=path(name):
                check(p.with_suffix(".sha256").read_text()==digest(p),"Prior cohort changed")
                self.past.extend(load(p)["rows"])
        self.used=historical()|ownership(self.past)
        self.index={}

    def jitter(self,role,i):
        if (role,i) not in self.index:
            x=tuple(round(self.rng.uniform(-v,v),4) for v in (2,3,4))
            check(x not in self.used,"Duplicate reset")
            self.index[role,i]=x
            self.used.add(x)
        return self.index[role,i]

    def add(self,role,i,layout,goal,**setup):
        jitter=list(self.jitter(role,i))
        g=tag(self.name,role,i,jitter)
        row=dict(group=g,role=role,draw=i,jitter=jitter,layout=layout,goal=list(goal),**setup)
        row.update(slot=tag(g,layout,goal,setup))
        self.rows.append(row)
        return row

    def seal(self,description,files,n):
        preflight()
        check(len(self.rows)==n,"Cohort budget")
        ownership(self.past+self.rows)
        p=path(self.name)
        check(not p.exists(),"Duplicate registration")
        inputs={str(f.relative_to(ROOT)):digest(f) for f in files}
        data=dict(name=self.name,base=digest(MANIFEST),inputs=inputs,description=description,rows=self.rows)
        publish(p,data)
        publish(p.with_suffix(".sha256"),digest(p).encode())
        return data


def source_files(extra):
    from .collect import SOURCES
    return list(SOURCES)+[HERE/n for n in ("policy.py","features.py","executor.py","actuator.py",
            "control_data.py","feedback.py","actors.py","handoff.py","replay.py","cohorts.py","supplement.py",
            "visual_judge.py","qualify.py")]+list(extra)


def pin_source(data):
    src=data["inputs"]
    d=digest(serial(src))
    receipt(OUT/"sources"/(d+".json"),src)
    for key,sha in src.items():
        target=OUT/"source-archive"/sha
        if not target.exists():
            publish(target,(ROOT/key).read_bytes())
        check(digest(target)==sha,"Archived code mismatch")
    return d


def audit_registration(name,r):
    folder=OUT/"slots"/r["slot"]
    t=load(folder/"started.json")
    check(t["cohort"]==digest(path(name)) and t["row"]==digest(serial(r)) and
          t["code"]==digest(serial(load(path(name))["inputs"])),"Extension lineage")
    return folder
