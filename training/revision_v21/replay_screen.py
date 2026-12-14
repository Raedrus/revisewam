"""Exhaustive policy-origin proof after both screening decisions have closed.

No simulator or teacher is started. The child receives only the signed packet
and candidate identifier used at execution. Reconstruct all proposed rows,
recurrent states, guards, approved targets and veto records bit-for-bit.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
import os
import time
import cv2
import numpy as np
from training.revision_v2.contracts import check,load,digest
from .contracts import HERE,REPORT,OUT,once
from .journal import verify_authority
from .roles import ROLES,schedule,config
from .recovery import wait_memory
from .executor import isolated
from .screen import check_motor
from .instrument import read


def run():
    cv2.setNumThreads(1)
    cfg=config()
    screen=REPORT/"place-screen.json"
    check(load(REPORT/"screen-readback.json")["original"]==digest(screen),"Readback missing")
    d=load(screen)
    ctx=verify_authority("actor_valid",d["authority"])
    check(ctx["bundle"]==d["bundle"],"Incompatible actor")
    trials={r["slot"]:r for r in d["rows"]}
    model=d["decision"]["candidate"]
    ledger=schedule(ROLES[1])
    ordered=sorted(ledger,key=lambda r:(r["arm"]!=model,r["arm"],r["layout"],r["draw"],r["ordinal"]))
    rows=[]
    folder=OUT/"replay-proof"
    folder.mkdir(parents=True,exist_ok=True)
    wait_memory(3250,cfg)
    with TemporaryDirectory(prefix="rw21-screen-proof-") as tmp:
        broker=isolated(Path(tmp),ctx["bundle"])
        try:
            for k,r in enumerate(ordered,1):
                wait_memory(1700,cfg)
                f=OUT/"slots"/r["slot"]
                receipt=folder/(r["slot"]+".json")
                if not receipt.exists():
                    m,info,cmd,crops=read(r,d["authority"])
                    log=check_motor(f,m,info,cmd,crops,r["arm"],broker)
                    once(receipt,dict(slot=r["slot"],seal=digest(f/"seal.json"),arm=r["arm"],
                         bundle=ctx["bundle"],program=digest(HERE/"replay_screen.py"),
                         checks=digest(HERE/"screen.py"),decisions=len(log),
                         by_stage=np.bincount(log["stage"],minlength=3).tolist(),
                         vetoes=int(np.count_nonzero(log["reason"]&12)),
                         overrides=int(np.count_nonzero(log["override"]))))
                result=load(receipt)
                trial=trials[r["slot"]]
                check(result["seal"]==trial["seal"]==digest(f/"seal.json") and
                      result["decisions"]==trial["decisions"] and result["arm"]==trial["arm"] and
                      result["bundle"]==ctx["bundle"] and result["checks"]==digest(HERE/"screen.py") and
                      result["program"]==digest(HERE/"replay_screen.py") and result["slot"]==r["slot"],
                      "Discontinuous proof")
                rows.append(result)
                print("EXACT",k,r["arm"],result["decisions"],flush=True)
        finally:
            broker.close()
    totals={}
    for arm in sorted({r["arm"] for r in rows}):
        v=[r for r in rows if r["arm"]==arm]
        totals[arm]=dict(trials=len(v),decisions=sum(r["decisions"] for r in v),
                by_stage=np.sum([r["by_stage"] for r in v],axis=0).tolist(),vetoes=sum(r["vetoes"] for r in v),
                overrides=sum(r["overrides"] for r in v))
    check(len(rows)==len(trials)==144,"Incomplete proof")
    once(REPORT/"screen-policy-replay.json",dict(screen=digest(screen),totals=totals,rows=rows,
        scope="All logged actor outputs, events, input hashes, applied targets and vetoes. Hardware measurements replayed. No simulator rollout or success credit."))
    print(totals)


if __name__=="__main__":
    run()
