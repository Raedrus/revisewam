"""Bind released tables to the campaign and the exact local evidence. Reporting process only."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse
import platform
import sys
import time
import numpy as np
from .contracts import HERE,ROOT,OUT,REPORT,SKILLS,SPEC_SHA,SPEC,digest,load,check,publish,verify
from .registry import PLAN,PARENT,MANIFEST,scheduled,preflight
from .cohorts import locked,ownership,path,receipt
from .replay import unpack

COHORTS=("skill_controls","judge_transfer","archive","interventions","k0_choice")


def ledger_row(name,row,registry):
    folder=OUT/"slots"/row["slot"]
    if name=="interventions" and not (folder/"seal.json").exists():
        from .quarantine import inspect,INCIDENT
        info=inspect(row)
        check(info in load(INCIDENT)["quarantined"],"Unexpected interruption")
        start=load(folder/"started.json")
        files=info["files"]
        check(load(folder/"command.json")["goal"]==row["goal"],"Changed original request")
        return dict(slot=row["slot"],role=row["role"],group=row["group"],draw=row["draw"],
           layout=row["layout"],requested=row["goal"],source=start["source"],
           controller=locked(name)["description"]["actor"],program=start["code"],registry=name,
           ticks=[info["issued_grasp"],0,0,0],branch=info["status"],start=start["started"],
           end=info["last_write"],origin=files["command.json"],decisions=files["policy.bin"],
           issued=files["issued.bin"],measured=None,rgb=None,native=None,terminal_stage=None,
           trial=None,incident=digest(INCIDENT))
    seal=load(folder/"seal.json")
    keys=("outcome.json","started.json","command.json","issued.bin","motion.npz")
    verify(folder,{k:seal[k] for k in keys})
    status=load(folder/"outcome.json")
    start=load(folder/"started.json")
    command=load(folder/"command.json")
    check(start["registry"]==digest(MANIFEST) and start.get("cohort",start["registry"])==registry,
          "Bad registration link")
    check(start["source"]==status["source"]==command["source"] and
          row["goal"]==command["goal"] and start["slot"]==row["slot"],"Changed goal or controller")
    check(digest(OUT/"sources"/(start["code"]+".json"))==start["code"],"Changed code anchor")
    log=np.fromfile(folder/"issued.bin",dtype=[("stage","i1"),("u","<f4",(9,))])
    check(len(log)==status["ticks"],"Incomplete issue receipt")
    charge=np.bincount(log["stage"],minlength=4).tolist()
    return dict(slot=row["slot"],role=row["role"],group=row["group"],draw=row["draw"],layout=row["layout"],
        requested=command["goal"],source=start["source"],controller=status.get("actor"),program=start["code"],
        registry=name,ticks=charge,branch=status["status"],start=start["started"],end=status["finished"],
        origin=seal["command.json"],decisions=seal.get("policy.bin"),issued=seal["issued.bin"],
        measured=seal["motion.npz"],rgb=seal["images.npz"],native=seal.get("sensors.mkv"),
        terminal_stage=seal["outcome.json"],trial=digest(folder/"seal.json"))


def build_ledger(name):
    data=scheduled() if name=="acquisition" else locked(name)["rows"]
    p=MANIFEST if name=="acquisition" else path(name)
    folder=REPORT/"ledgers"
    receipt(folder/(name+"-schedule.json"),load(p))
    title=folder/(name+".json")
    if title.exists():
        existing=load(title)
        check(existing["enrollment"]==digest(p),"Enrollment")
        return existing
    sha=digest(p)
    rows=[ledger_row(name,r,sha) for r in data]
    totals=Counter(x["role"] for x in rows)
    result=dict(enrollment=sha,count=len(rows),role_counts=dict(totals),
            first_ns=min(i["start"] for i in rows),last_ns=max(i["end"] for i in rows),episodes=rows)
    receipt(title,result)
    print(name,len(rows),flush=True)
    return result


def training_cost():
    fits=[]
    for f in sorted((OUT/"actors").glob("*/fit.json")):
        meta=load(f)
        bundle=f.with_name("bundle.json")
        verify(f.parent,load(bundle))
        u=meta["params"]
        stages=[]
        for j in SKILLS:
            tr=f.with_name(j+".json")
            if tr.exists():
                final=load(tr)[-1]
                stages.append(dict(stage=j,steps=final["step"],seconds=final["time"],
                                   result=final["train"]))
        fits.append(dict(model=f.parent.name,params=u,stages=stages,parent=meta.get("parent"),
                training_examples=len(meta["inputs"]),queries=len(meta.get("queries",{})),
                identity=digest(bundle),training_record=digest(f)))
    return fits


def export(names):
    preflight()
    records=[build_ledger(name) for name in names]
    roles=Counter()
    tick_totals=defaultdict(lambda:np.zeros(4,dtype=np.int64))
    rows=[]
    for item in records:
        roles.update(item["role_counts"])
        rows+=item["episodes"]
    schedules=[r for n in names for r in load(REPORT/"ledgers"/(n+"-schedule.json"))["rows"]]
    parents=ownership(schedules)
    for r in rows:
        tick_totals[r["source"]]+=r["ticks"]
    fits=training_cost()
    body=dict(architecture=SPEC_SHA,parent="42667e193da5b4d6018225012a1715ddb26688ef",
        parent_source_count=len(load(PARENT/"protocol.json")["sources"]),roles=dict(roles),
        cohorts=names,attempts=len(rows),reset_parents=len(parents),
        source_ticks={k:v.tolist() for k,v in tick_totals.items()},
        fully_sealed=sum(r["trial"] is not None for r in rows),
        interrupted=[r["slot"] for r in rows if r["trial"] is None],
        measured_transitions=sum(sum(r["ticks"]) for r in rows if r["trial"] is not None),
        interrupted_issues=sum(sum(r["ticks"]) for r in rows if r["trial"] is None),
        active_simulation_slot_seconds=round(sum(r["end"]-r["start"] for r in rows)*1e-9,3),
        rgb_native=sum(bool(r["native"]) for r in rows),acquisition_fits=fits,
        corrections=sum(load(p)["asked"] for p in (OUT/"place-queries").glob("*.json")),
        actor_training_seconds=sum(k["seconds"] for f in fits for k in f["stages"]),
        model_jobs=[load(p) for p in sorted((OUT/"fit-budget").glob("*.end.json"))])
    return body


def hashes():
    roots=[ROOT/"sim/revisewam_v2",HERE,REPORT]
    sources=[file for root in roots for file in root.rglob("*") if file.is_file()
             and "__pycache__" not in file.parts and ".pytest_cache" not in file.parts and
             file.name!="SHA256SUMS" and not file.name.endswith(".pending")]
    sources+=list((ROOT/"plans").glob("revision-v2-*"))
    sources+=[SPEC,ROOT/"training/world_model/models_v2.py",ROOT/"handoff/check_v2.py",
              ROOT/"handoff/v2_checks.py",ROOT/"handoff/V2_01.md"]
    return "".join(f"{digest(p)}  {p.relative_to(ROOT)}\n" for p in sorted(set(sources)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="*")
    p.add_argument("--seal",action="store_true")
    args=p.parse_args()
    if not args.seal:
        for n in args.names:
            check(n in ("acquisition",*COHORTS),"Unexpected cohort")
            build_ledger(n)
    else:
        check(not args.names,"Full release only")
        record=export(["acquisition",*COHORTS])
        receipt(REPORT/"evidence.json",record)
        publish(REPORT/"SHA256SUMS",hashes().encode())
        print("Evidence root",digest(REPORT/"SHA256SUMS"))
