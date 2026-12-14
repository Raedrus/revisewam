"""Reserve only untouched OI training rows after the pre-PLACE actor timeout.

Leave all original bytes and the 32 assigned denominator intact. This module
does not own validation or any authority to replace failed attempts.
"""
from pathlib import Path
import time
import sys
import os
import traceback
import numpy as np
from training.revision_v2.contracts import check, digest, load, verify
from .contracts import OUT, REPORT, HERE, once
from .roles import schedule, ROLES, SCHEDULE, config
from .journal import capacity, verify_authority

SLOT = "67294a412038f6c4f967"
ROLE = ROLES[0]
AUTH = "9cff5bf81279684f97ff8d54ab66e113decee6422047383ce3ff3e245b4de041"
INCIDENT = REPORT/"rollin-interruption.json"


def interrupted():
    d = OUT/"slots"/SLOT
    check(not (d/"seal.json").exists() and load(d/"started.json")["authority"]==AUTH,"Interruption identity")
    issued = np.fromfile(d/"issued.bin",dtype=[("stage","i1"),("action","<f4",9)])
    check(len(issued)==97 and np.all(issued["stage"]==0) and (d/"policy.bin").stat().st_size==97*648,
          "Interrupted before PLACE")
    return dict(slot=SLOT,files={p.name:digest(p) for p in d.iterdir()},status="actor_deadline_during_grasp",
                charged=True,eligible=False,issued=97,query_rows=0)


def seal():
    verify_authority(ROLE,AUTH)
    rows=[r for r in schedule(ROLE) if r["layout"]=="OI"]
    log = OUT/"logs/actor_rollin_fit-OI-1797220131899331973.log"
    check(load(log.with_suffix(".json"))["exit"]==1 and "ValueError: Actor deadline" in log.read_text(),
          "Wrong failure")
    check(rows[1]["slot"]==SLOT and all(not (OUT/"slots"/r["slot"]).exists() for r in rows[2:]),"Scope")
    first=OUT/"slots"/rows[0]["slot"]
    verify(first,load(first/"seal.json"))
    rec=dict(authority=AUTH,schedule=digest(SCHEDULE),log=digest(log),first=digest(first/"seal.json"),
             interrupted=interrupted(),remaining=[r["slot"] for r in rows[2:]],program=digest(Path(__file__)),
             disposition="No replacement. Missing trajectory cannot be a teacher query or an accepted trial. Training only. Same surviving query pool for every arm. No changes to screen, controls or gates.")
    once(INCIDENT,rec)
    print(rec["interrupted"]["status"],len(rec["remaining"]),"remaining OI",flush=True)


def check_incident():
    rec=load(INCIDENT)
    check(rec["schedule"]==digest(SCHEDULE) and rec["interrupted"]==interrupted() and
          rec["program"]==digest(Path(__file__)) and rec["authority"]==AUTH, "Incident changed")
    return rec


def host_available():
    return int(next(line.split()[1] for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:")))//1024


def wait_memory(mib,cfg):
    while host_available()<mib:
        capacity(cfg)
        print("Holding for RAM",host_available(),"MiB, require",mib,flush=True)
        time.sleep(12)


def resume():
    # Verify the original collector byte-for-byte. Filter only its input schedule.
    from . import record
    cfg=config()
    verify_authority(ROLE,AUTH)
    rec=check_incident()
    rows=[r for r in schedule(ROLE) if r["layout"]=="OI"]
    check([r["slot"] for r in rows[2:]]==rec["remaining"] and
          digest(OUT/"slots"/rows[0]["slot"]/"seal.json")==rec["first"],"Ledger mismatch")
    check(all((OUT/"slots"/r["slot"]/"seal.json").exists() for r in schedule(ROLE) if r["layout"]=="IO"),
          "Run serially after IO")
    wait_memory(8400,cfg)
    Path("/proc/self/oom_score_adj").write_text("850")
    def pending(role):
        check(role==ROLE,"Training recovery only")
        return rows[2:]
    record.schedule=pending
    original=record.capacity
    def protected(p):
        wait_memory(2150,p)
        original(p)
    record.capacity=protected
    record.worker(ROLE,"OI",AUTH)


if __name__=="__main__":
    if sys.argv[1:] == ["seal"]:
        seal()
    elif sys.argv[1:] == ["resume"]:
        try:
            resume()
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Wrong operation")
