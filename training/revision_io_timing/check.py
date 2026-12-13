"""Direction-only check on seven earlier, already examined same-condition starts."""
import csv
import numpy as np
from unittest.mock import patch
from . import sensors as s
from .compare import collect,labels,table,direction

CHECK=s.ROOT/"plans/revision-io-timing-check.md"
EARLIER=s.ROOT/"outputs/revision-forecast-20261212-v1"
REPORT=s.ROOT/"reports/revision-forecast-20261212"
TESTS=[("start",0,"tab_z",-1),("lift",0,"offset",-1),("lift",0,"depth",1),
       ("arrival",0,"offset",-1),("arrival",0,"code_0_1",1),("descent",50,"delta_asymmetry",1),
       ("descent",87,"across",-1),("descent",90,"xy",-1),("descent",94,"height",-1),
       ("decision",0,"xy",-1)]+[("descent",i,"height",-1) for i in range(89,100) if i!=94]


def registry():
    for src,report,cohort in [(s.SOURCE,s.PRIOR,"nearby"),(EARLIER,REPORT,"earlier")]:
        entries={r.split("  ")[1]:r[:64] for r in (report/"SHA256SUMS").read_text().splitlines()}
        for name in ("manifest.json","evaluated.sha256.json"):
            s.verify(src,{name:entries[str((src/name).relative_to(s.ROOT))]})
        s.verify(src,s.read(src/"evaluated.sha256.json"))
        jobs=sorted(s.read(src/"manifest.json")["scenes"],key=lambda j:j["reset"])
        selected=[j for j in jobs if j["layout"]=="IO" and j["pickup_condition"]=="close"
                  and (cohort=="earlier" or j["reset"]>=12)]
        s.require(len(selected)==(3 if cohort=="earlier" else 4),"Unrecognized comparison")
        for i,j in enumerate(selected,1):
            yield src,cohort,i,j["scene_id"],j["branches"]["32"]


def extract():
    s.configure("cpu")
    panel=s.load_panel()
    offset=s.load_local("timing_hold","outputs/mini-pilot-v2/held_offset.py").held_offset
    rows=[]
    with s.torch.no_grad():
        for src,cohort,i,sid,tid in registry():
            with patch.object(s,"SOURCE",src):
                rows.append(s.extract(i,sid,tid,offset,panel)|dict(cohort=cohort))
    for e in panel.values():
        e.assert_frozen()
    s.store(s.OUT/"other-features.json",rows)
    s.store(s.OUT/"other-lock.json",s.seal(s.ROOT,[p.relative_to(s.ROOT) for p in
            [s.OUT/"other-features.json",s.OUT/"lock.json",CHECK,s.HERE/"check.py"]]))
    return rows


def grade(rows):
    by={}
    for folder in (s.PRIOR,REPORT):
        path=folder/"executions.csv"
        entries={r.split("  ")[1]:r[:64] for r in (folder/"SHA256SUMS").read_text().splitlines()}
        s.verify(folder,{path.name:entries[str(path.relative_to(s.ROOT))]})
        with path.open() as f:
            for r in csv.DictReader(f):
                by[r["trial"]]=r
    y=[]
    for row in rows:
        t=by[row["trial"]]
        s.require(t["scene"]==row["scene"] and t["command"]=="32" and t["released"]=="True"
                  and t["status"] in ("seated","failed"),"Ineligible comparison")
        y.append(int(t["status"]=="seated"))
    return np.array(y)


def run():
    s.verify(s.ROOT,s.read(s.OUT/"lock.json")["sources"])
    broad=s.read(s.OUT/"features.json")
    others=extract()
    s.require(len({r["trial"] for r in broad+others})==19,"Duplicate recording")
    output=[]
    for group,rows,y in (("broad",broad,labels(broad)),("other",others,grade(others))):
        keys,x=collect(rows)
        for stage,t,name,sign in TESTS:
            v=x[:,keys.index((stage,t,name))]
            output.append(dict(group=group,stage=stage,tick=t,name=name,higher_for_seat=sign==1,
                       agreement=direction(v*sign,y),seats=int(y.sum()),misses=int(len(y)-y.sum()),
                       seat_min=v[y==1].min(),seat_max=v[y==1].max(),
                       miss_min=v[y==0].min(),miss_max=v[y==0].max()))
        if group=="other":
            table("other-records",[dict(cohort=r["cohort"],trial=r["trial"],reset=r["reset"],
                seat=int(y[i]),decision=r["decision"],**{f"{a}_{t}_{k}":x[i,keys.index((a,t,k))] for a,t,k,_ in TESTS})
                for i,r in enumerate(rows)])
    table("consistency",output)


if __name__=="__main__":
    run()
