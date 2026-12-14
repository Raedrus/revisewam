"""After feedback is frozen, grade the independent validation set in isolation."""
from collections import Counter
from .contracts import REPORT,OUT,load,verify,check,digest,publish
from .registry import scheduled,MANIFEST
from .replay import audit,parity,camera,unpack
from .handoff import arrival
from .evaluate import physical
from .feedback import feedback


def run():
    result=load(REPORT/"judge.json")
    review=OUT/"review/judge_valid"
    check(result["review"]==digest(review/"blind.json"),"Judge not frozen")
    rows={x["slot"]:x for x in scheduled() if x["role"]=="judge_valid"}
    calls=load(review/"blind.json")["calls"]
    orders=load(review/"order.json")
    records=[]
    hands=0
    for entry,c,(p,score) in zip(orders,calls,result["predictions"],strict=True):
        name=entry["id"]
        folder=OUT/"slots"/name
        row=rows[name]
        m,_,status=audit(row)
        b=status["boundaries"]
        q=m["q"][b["arrival"]]
        sensed=arrival(camera(folder/"arrival-wrist.png"),q)
        hands+=int(sensed is True)
        verdict=physical(name)
        records.append(dict(slot=name,layout=row["layout"],group=row["group"],judge=p,review=c,
                     physical=verdict["status"],sensor_arrival=sensed,
                     released=status["open_commanded"],seal=entry["seal"]))
    totals=Counter((x["layout"],x["judge"],x["physical"]) for x in records)
    report=dict(scope="independent post-freeze audit only, cannot select training examples",
        arms="IO/OI free teacher. These draws do not measure learned-policy ability.",
        registry=digest(MANIFEST),detector=digest(REPORT/"judge.json"),
        counts={" ".join(k):v for k,v in totals.items()},
        n_groups=len(set(x["group"] for x in records)),confirmed_arrivals=hands,results=records)
    path=REPORT/"instrument-audit.json"
    if not path.exists():
        publish(path,report)
    check(report==load(path),"Independent audit changed")
    print(report["counts"],"arrival",hands)


if __name__=="__main__":
    run()
