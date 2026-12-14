"""Host-aware dispatch for the already allocated validation ledger.

Run at most one simulator when another job is resident. Capacity checks never
substitute a new attempt. On an incident, verify all existing receipts first.
"""
import subprocess
import time
import os
import sys
from pathlib import Path
from training.revision_v2.contracts import check, load, publish, ROOT, digest
from .contracts import OUT, HERE, REPORT
from .recovery import wait_memory, host_available
from .roles import ROLES, schedule, config
from .journal import capacity, consumed, verify_authority, bind
from .run import authority


def worker(layout,key,resource_key):
    from . import record
    cfg=config()
    verify_authority("validation-host",resource_key)
    Path("/proc/self/oom_score_adj").write_text("850")
    wait_memory(8000,cfg)
    def monitor(p):
        wait_memory(2400,p)
        capacity(p)
    record.capacity=monitor
    record.worker(ROLES[1],layout,key)


def launch():
    cfg=config()
    role=ROLES[1]
    from .fit_actor import verified
    offline=load(REPORT/"actor-offline.json")
    check(offline["bundle"]==verified() and offline["source"]==digest(HERE/"check_actor.py") and
          len(offline["rows"])==12,"Missing isolated replay")
    key=authority(role)
    resource_key=bind("validation-host",[HERE/"workstation.py",HERE/"recovery.py",HERE/"instrument.py",
             HERE/"journal.py",REPORT/(role+"-authority.json"),HERE/"check_actor.py",REPORT/"actor-offline.json",
             HERE/"job.sh",HERE/"audit.py", HERE/"exposures.py", ROOT/"training/revision_v2/evaluate.py",
             ROOT/"training/fixture_seat_evaluation/terminal.py",ROOT/"reports/revision-v2-20261214/judge.json",
             ROOT/"outputs/revision-v2-20261214/review/judge.sha256.json"],
             dict(min_launch_mib=8000,min_continue_mib=2400,one_at_a_time=True,authority=key))
    for layout in ("IO","OI"):
        log=OUT/"logs"/f"validation-{layout}-{time.time_ns()}.log"
        print("Launching",layout,log,flush=True)
        with log.open("xb") as stream:
            p=subprocess.run([sys.executable,"-u","-B","-m","training.revision_v21.workstation",
                              layout,key,resource_key],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        publish(log.with_suffix(".json"),dict(layout=layout,exit=p.returncode,authority=key,host=resource_key))
        check(p.returncode==0,"Worker interruption")
    for r in schedule(role):
        check(consumed(OUT/"slots"/r["slot"],r,key),"Incomplete panel")


if __name__=="__main__":
    if sys.argv[1:]==["validation"]:
        launch()
    elif len(sys.argv)==4 and sys.argv[1] in ("IO","OI"):
        try:
            worker(*sys.argv[1:])
        except BaseException:
            import traceback
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        os._exit(0)
    else:
        raise ValueError("Expected validation")
