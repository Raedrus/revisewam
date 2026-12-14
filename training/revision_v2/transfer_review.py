"""Anonymous independent calibration for the existing visual judge under different pickup supports."""
import argparse
import random
from collections import Counter
import numpy as np
import cv2
from .contracts import OUT,REPORT,digest,publish,load,check,verify
from .registry import PLAN
from .cohorts import locked,path,audit_registration,receipt
from .visual_judge import pair,restore

NAME="judge_transfer"
BASE=OUT/"review"/NAME


def panel():
    eligible=[]
    for row in locked(NAME)["rows"]:
        folder=audit_registration(NAME,row)
        verify(folder,load(folder/"seal.json"))
        if load(folder/"outcome.json")["status"]=="withdrawn":
            eligible.append(row["slot"])
    random.Random(907184).shuffle(eligible)
    check(eligible,"No eligible images")
    files={}
    for i in range(0,len(eligible),8):
        line=[]
        for j,slot in enumerate(eligible[i:i+8]):
            a,b=pair(OUT/"slots"/slot)
            tile=np.hstack([a[362:663,398:865],b[200:501,696:1064]]).copy()
            cv2.putText(tile,str(i+j+1),(9,36),cv2.FONT_HERSHEY_DUPLEX,1.,(12,12,12),2,cv2.LINE_AA)
            line.append(tile)
        if len(line)%2:
            line.append(np.zeros_like(line[0]))
        image=np.vstack([np.hstack(line[j:j+2]) for j in range(0,len(line),2)])
        ok,buf=cv2.imencode(".png",cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        check(ok,"Panel encoding")
        key=f"{i//8}.png"
        publish(BASE/key,buf.tobytes())
        files[key]=digest(BASE/key)
    publish(BASE/"mapping.json",dict(ordered=eligible,schedule=digest(path(NAME)),images=files))
    print("Anonymous views",len(eligible),len(files),flush=True)


def close(calls):
    data=locked(NAME)
    r=load(BASE/"mapping.json")
    check(r["schedule"]==digest(path(NAME)),"Wrong validation schedule")
    verify(BASE,r["images"])
    ids=r["ordered"]
    check(len(calls)==len(ids) and set(calls).issubset("smu"),"Missing visual judgments")
    receipt(BASE/"blind.json",dict(mapping=digest(BASE/"mapping.json"),votes=calls))
    judge=restore()
    seen={row["slot"]:row for row in data["rows"]}
    table=[]
    for slot,call in zip(ids,calls):
        folder=OUT/"slots"/slot
        verify(folder,load(folder/"seal.json"))
        pred,d=judge.predict(*pair(folder))
        table.append(dict(slot=slot,seal=digest(folder/"seal.json"),blind=call,automated=pred,
             distance=d,layout=seen[slot]["layout"]))
    known=[a for a in table if "u" not in (a["blind"],a["automated"])]
    fp=sum(a["blind"]=="m" and a["automated"]=="s" for a in known)
    acc=sum(a["blind"]==a["automated"] for a in known)/max(1,len(known))
    coverage=len(known)/len(table)
    cfg=load(PLAN)["judge"]
    pos=sum(a["blind"]=="s" for a in known)
    ok=bool(len(known)>=cfg["min_known"] and fp<=cfg["max_false_seats"] and
         acc>=cfg["min_accuracy"] and coverage>=cfg["min_coverage"] and
         pos>=cfg["min_positive"] and len(known)-pos>=cfg["min_negative"])
    result=dict(schedule=digest(path(NAME)),judge=digest(REPORT/"judge.json"),
          blind=digest(BASE/"blind.json"),attempts=len(seen),eligible=len(table),
          coverage=coverage,false_seats=fp,accuracy=acc,passed=ok,
          counts={layout:dict(Counter(a["blind"]+a["automated"] for a in table if a["layout"]==layout))
                  for layout in ("IO","OI")},rows=table)
    receipt(REPORT/"judge-transfer.json",result)
    print({k:v for k,v in result.items() if k!="rows"})


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("votes",nargs="?")
    a=arg.parse_args()
    if a.votes:
        close(a.votes)
    else:
        panel()
