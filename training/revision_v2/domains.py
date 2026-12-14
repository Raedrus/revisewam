"""Constrain the registered K=0 experiment to its independently authorized feedback domain."""
from collections import Counter
from .effects import approved,identifiable,DEVELOP,ARCHIVE,add_archive_rows,add_interventions
from .cohorts import locked,path,receipt,Register
from .contracts import OUT,REPORT,HERE,load,digest,check
from .registry import MANIFEST


def close_transfer():
    s=approved()
    domain=locked("judge_transfer")
    failure=load(REPORT/"judge-transfer.json")
    old=load(REPORT/"judge.json")
    check(failure["schedule"]==digest(path("judge_transfer")) and not failure["passed"]
          and failure["judge"]==digest(REPORT/"judge.json") and old["passed"],"Wrong scope")
    check(not path("probes").exists(),"Probe already enrolled")
    k=identifiable(s["bundle"])
    check(k==domain["description"]["k0"],"K0 registration changed")
    attempts=domain["rows"]
    cfg=load(DEVELOP)
    check(len(attempts)==cfg["judge_transfer"]["attempts"],"Missing transfer records")
    stages=Counter(load(OUT/"slots"/r["slot"]/"outcome.json")["status"] for r in attempts)
    check(sum(stages.values())==len(attempts),"Incomplete accounting")
    record=dict(registry=digest(MANIFEST),cohort=digest(path("judge_transfer")),
           closed=digest(REPORT/"judge-transfer.json"),development=digest(DEVELOP),
           archive=digest(ARCHIVE),actor=s["bundle"],feedback="IO/OI free pickup only",
           monitor="No supported-placement feedback, even for selection or verification",
           qualification=digest(REPORT/"actor-qualified.json"),statuses=dict(stages),
           reason="Insufficient qualified review evidence on changed supports. Architecture sections 5.4 and 8.4.",
           action=dict(decision="inconclusive",attempts=0,unspent=cfg["action"]["attempts"]),
           hand=dict(decision="inconclusive",attempts=0,unspent=cfg["hand"]["attempts"]),
           wider=False,extra=False,eligible_k0=k["eligible"],basis=k)
    receipt(REPORT/"probe-exit.json",record)
    print(record,flush=True)


def require_scope(name,data):
    check(name in ("archive","interventions"),"Unsupported study")
    exit=load(REPORT/"probe-exit.json")
    check(exit["archive"]==digest(ARCHIVE) and exit["closed"]==digest(REPORT/"judge-transfer.json")
         and exit["qualification"]==digest(REPORT/"actor-qualified.json") and
         not exit["wider"] and not exit["extra"] and exit["eligible_k0"],"No K0 authorization")
    selected=approved()
    check(data["description"]["actor"]==exit["actor"]==selected["bundle"] and
          data["description"]["k0"]==exit["basis"] and
          load(REPORT/"judge.json")["passed"],"Shifted actor or missing old-task feedback")
    cfg=load(ARCHIVE)
    bank=Register(name,cfg["seed"]+int(name=="interventions"))
    n=(add_archive_rows if name=="archive" else add_interventions)(bank,cfg)
    check(data["rows"]==bank.rows and n==len(data["rows"]),"Changed task or sample allocation")
    for row in data["rows"]:
        if row["role"] in ("A_fit","A_valid"):
            check(row["layout"]=="tray","Placement feedback in A")
        else:
            check(row["role"] in ("B_old_fit","B_old_valid","dynamics_intervene")
              and row["layout"] in ("IO","OI") and row["gap"] is None and row["mode"]=="free",
              "Current judge is authorized on free-pickup IO and OI only")


if __name__=="__main__":
    close_transfer()
