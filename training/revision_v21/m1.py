"""Independent pre-validation readback of the finite sensor-only development ledger."""
from collections import Counter
from pathlib import Path
import ast
import json
from training.revision_v2.contracts import ROOT, digest, load, verify, check
from .contracts import OUT,REPORT,PLAN,HERE,once
from .roles import config,ROLES,schedule,SCHEDULE
from .regression import run as regression
from .recovery import SLOT,check_incident
from .journal import verify_authority
from .corrections import DIR,read


def readback():
    cfg=config()
    d=load(REPORT/"instrument.json")
    check(d["source"]==digest(HERE/"instrument.py") and d["regression"]==regression(),"Sensor replay changed")
    verify_authority(ROLES[0],d["authority"])
    schedule_all=[r for role in ROLES for r in schedule(role)]
    fit=schedule(ROLES[0])
    training=set(r["slot"] for r in fit)
    complete=training-{SLOT}
    check(len({r["group"] for r in schedule_all})==12 and
          len({tuple(r["jitter"]) for r in schedule_all})==12 and
          len({r["slot"] for r in schedule_all})==176, "Lineage collision")
    hist={r["slot"]:r for r in d["attempts"]}
    check(set(hist)==training and hist[SLOT]==check_incident()["interrupted"],"Denominator")
    native=load(REPORT/"actor_rollin_fit-native.json")
    check(native["source"]==digest(HERE/"exposures.py") and
          {r["slot"] for r in native["rows"]}==complete,"Exposure coverage")
    for r in native["rows"]:
        check(hist[r["slot"]]["seal"]==r["seal"]==digest(OUT/"slots"/r["slot"]/"seal.json"),"Seal")
    q=load(REPORT/"queries.json")
    counts=Counter()
    evidence=[]
    for row in fit:
        slot=row["slot"]
        rec=DIR/(slot+".json")
        check(digest(rec)==q["answers"][slot],"Changed correction")
        counts.update(dict(zip(q["phases"],load(rec)["phases"])))
        target=read(row,True)
        if target:
            evidence.append(slot)
    check(set(evidence)==complete and q["supported"],"No correction coverage")
    log=OUT/"logs/fit.log"
    new=OUT/"logs/fit-replayed.log"
    recovery=load(REPORT/"fit-interruption.json")
    check(digest(log)==recovery["log"] and
          digest(OUT/"interrupted_fit/P1-21341/started.json")==recovery["original"],"Fit crash log changed")
    def key(line):
        data=ast.literal_eval(line.split(" ",2)[-1])
        del data["seconds"]
        return data
    original=[key(k) for k in log.read_text().splitlines() if k.startswith("P1 ")]
    repeated=[key(k) for k in new.read_text().splitlines() if k.startswith("P1 21341 ")]
    check(original==repeated[:len(original)] and len(original)==2,"Compute replay drift")
    packet=dict(schedule=digest(SCHEDULE),plan=digest(PLAN),authority=d["authority"],
        program=digest(Path(__file__)),fit_interruption=digest(REPORT/"fit-interruption.json"),
        lost_before_place=digest(REPORT/"rollin-interruption.json"),
        sensor_tests=digest(OUT/"logs/prefit-tests.log"),recorded_regression=d["regression"],
        assigned=len(fit),completed=len(complete),interrupted=1,forbidden_retries=0,
        proposals=sum(r.get("decisions",0) for r in hist.values()),
        exact_replays=sum(r.get("exact_replays",0) for r in hist.values()),
        native_pairs=native["exposures"],queried_states=sum(counts.values()),phases=dict(counts),
        resumed_same_seed_progress=[x["step"] for x in original],
        verdict="Instrumentation checked on all complete roll-ins. One lost GRASP prefix is charged and supplies no PLACE states. No qualification or confirmation credit.")
    once(REPORT/"M1.json",packet)
    print(json.dumps(packet,indent=2))


if __name__=="__main__":
    readback()
