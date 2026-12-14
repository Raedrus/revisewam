"""Conservative fit accounting. Wall seconds include host work and data transfer."""
from contextlib import contextmanager
from datetime import datetime
import fcntl
import os
import signal
import time
from .contracts import OUT,check,load,publish,digest
from .effects import ARCHIVE


@contextmanager
def model_budget(phase):
    ledger=OUT/"fit-budget"
    ledger.mkdir(parents=True,exist_ok=True)
    with (ledger/"activity.lock").open("a") as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=load(ARCHIVE)
        deadline=datetime.fromisoformat(plan["deadline"]).timestamp()
        start=time.time()
        spent=0.
        for p in ledger.glob("*.start.json"):
            paid=p.with_name(p.name.replace(".start.",".end."))
            if paid.exists():
                result=load(paid)
                check(result["charge"]==digest(p),"Accounting drift")
                spent+=result["elapsed"]
            else:
                # No negative refund on a crashed worker. Bound an interrupted charge
                # by the alarm interval authorized before that process was launched.
                prior=load(p)
                spent+=min(start-prior["start"],prior["allowance"])
        remaining=min(plan["train"]["max_gpu_hours"]*3600-spent,deadline-start-60)
        check(remaining>0,"No fit compute remaining")
        stamp=str(time.time_ns())
        begin=ledger/(stamp+".start.json")
        publish(begin,dict(start=start,phase=phase,plan=digest(ARCHIVE),spent=spent,allowance=remaining))
        def expired(*_):
            raise TimeoutError("Model-fit compute ceiling")
        old_handler=signal.signal(signal.SIGALRM,expired)
        signal.setitimer(signal.ITIMER_REAL,remaining)
        ok=False
        try:
            yield
            ok=True
        finally:
            signal.setitimer(signal.ITIMER_REAL,0)
            signal.signal(signal.SIGALRM,old_handler)
            publish(ledger/(stamp+".end.json"),dict(charge=digest(begin),elapsed=time.time()-start,completed=ok))
