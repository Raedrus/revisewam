"""Use the original extractor on sealed trials only. Never fill missing measurements."""
import io
import numpy as np
import torch
from .contracts import OUT,REPORT,digest,check,load,publish
from .cohorts import receipt
from .quarantine import checked,classify,INTERRUPTED,NAME,INCIDENT
from .dataset import CACHE,extract,check_keys,lineage,read


def evidence():
    data=checked()
    recovery=load(REPORT/"recovery.json")
    check(recovery["incident"]==digest(INCIDENT) and recovery["sealed"]==52,"Invalid recovery")
    for r in data["rows"]:
        check(classify(r)==("interrupted" if r["slot"] in INTERRUPTED else "sealed"),"Unexpected branch")
    return data


def run():
    torch.set_num_threads(1)
    data=evidence()
    receipts={}
    for r in data["rows"]:
        if r["slot"] in INTERRUPTED:
            continue
        role=r["role"]
        check(role=="dynamics_intervene","Outside scope")
        p=CACHE/role/(r["slot"]+".npz")
        if not p.with_suffix(".json").exists():
            item=extract(NAME,r,data["description"]["actor"],None)
            check_keys(role,item)
            blob=io.BytesIO()
            np.savez(blob,**item)
            publish(p,blob.getvalue())
            publish(p.with_suffix(".json"),dict(lineage=lineage(NAME,r),payload=digest(p)))
        read(NAME,r)
        receipts[r["slot"]]=digest(p.with_suffix(".json"))
    check(len(receipts)==52,"Incomplete cache")
    receipt(REPORT/"intervention-inputs.json",dict(recovery=digest(REPORT/"recovery.json"),
           observations=receipts,missing=sorted(INTERRUPTED)))
    print("52 sealed, two instrument faults, all 54 charged")


if __name__=="__main__":
    run()
