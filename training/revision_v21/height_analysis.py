"""Sensor read and physically independent scoring for the matched vertical-intent comparison."""
from collections import Counter,defaultdict
import sys
import time
import cv2
from training.revision_v2.contracts import check,digest,load
from .contracts import HERE,OUT,REPORT,once
from .height_probe import ROLE,PLAN,LOCK,READY,STORE,LEDGER,FREEZE,ARMS
from .contrast_analysis import measure
from .review_labels import annotate,inputs
from .journal import verify_authority

SENSOR=REPORT/"height-sensor.json"
EXTERNAL=REPORT/"height-external.json"
LEVELS=(13,15,17)


def summary(rows,key):
    check(len(rows)==len({r["slot"] for r in rows})==96,"Lost attempt")
    menus=defaultdict(dict)
    for r in rows:
        x,z=r["goal"]
        index=r["group"],r["mode"],r["layout"],r["replicate"]
        check(x==0 and z in LEVELS and z not in menus[index],"Wrong action")
        menus[index][z]=r
    check(len(menus)==32 and all(set(m)==set(LEVELS) for m in menus.values()),"Broken menu")
    choices=[]
    for (group,mode,layout,rep),m in menus.items():
        good=all(r["matched"] for r in m.values())
        check(len({r["match"] for r in m.values()})==1,"Broken match")
        y={z:m[z][key] for z in LEVELS}
        choices.append(dict(group=group,mode=mode,layout=layout,replicate=rep,matched=good,
            known=all(b is not None for b in y.values()),win=[z for z,b in y.items() if b is True],
            gains=[z for z in LEVELS[1:] if good and y[13] is False and y[z] is True],
            losses=[z for z in LEVELS[1:] if good and y[13] is True and y[z] is False]))
    def family(mode=None,layout=None):
        sub=[c for c in choices if (mode is None or c["mode"]==mode) and (layout is None or c["layout"]==layout)]
        def repeated(direction,z):
            by=Counter((c["group"],c["mode"],c["layout"]) for c in sub if z in c[direction])
            return len({g for (g,_,_),n in by.items() if n==2})
        return dict(menus=len(sub),complete=sum(c["known"] and c["matched"] for c in sub),
            any_win=sum(bool(c["win"]) for c in sub),
            fixed={str(z):sum(z in c["win"] for c in sub) for z in LEVELS},
            gain={str(z):sum(z in c["gains"] for c in sub) for z in LEVELS[1:]},
            loss={str(z):sum(z in c["losses"] for c in sub) for z in LEVELS[1:]},
            repeated_gain_parents={str(z):repeated("gains",z) for z in LEVELS[1:]},
            repeated_loss_parents={str(z):repeated("losses",z) for z in LEVELS[1:]})
    return dict(overall=family(),families={m+"-"+l:family(m,l) for m in ("free","flat2") for l in ("IO","OI")},
                choices=choices)


def sensor(votes):
    check(not EXTERNAL.exists(),"Already graded")
    p=load(LOCK)
    ctx=verify_authority(ROLE,p["authority"])
    verify_authority("inspector-matched-freeze",p["freeze"])
    check(p["freeze"]==digest(FREEZE) and p["source"]==digest(READY) and ctx["n"]==p["n"]==96,
          "Mismatched lock")
    tokens=load(READY)["items"]
    calls={z["id"]:z for z in p["rows"]}
    check(len(calls)==len(p["rows"])==len(tokens) and all(calls[t["id"]]["seal"]==t["seal"] for t in tokens),
          "Incomplete calls")
    annotate(tokens,STORE,votes,lambda t:inputs(t,OUT/"slots"/t["id"]))
    check(p["locked_ns"]<(STORE/"primary.json").stat().st_mtime_ns,"Late calls")
    refs={r["id"]:r for r in load(STORE/"consensus.json")["rows"]}
    rows=[]
    for r in load(LEDGER)["rows"]:
        i=r["slot"]
        s=measure(r,refs.get(i),p["authority"],ctx["bundle"])
        check((s["status"]=="withdrawn")==(i in calls),"Missing outcome")
        if i in calls:
            check(s["seal"]==calls[i]["seal"],"Unbound calls")
        accepted=all(s[k] is True for k in "LCAOW")
        results={k:(calls[i][k]["call"] if i in calls else None) for k in ARMS}
        by={k:({"s":True,"m":False,"u":None}[v] if accepted else s["Y"]) for k,v in results.items()}
        rows.append(dict(**s,calls=results,credits=by,primary=by["inspector"],eligible=accepted))
    once(SENSOR,dict(plan=digest(PLAN),source=digest(HERE/"height_analysis.py"),forecasts=digest(LOCK),
        reference=digest(STORE/"consensus.json"),rows=rows,primary=summary(rows,"primary"),blind=summary(rows,"Y")))
    print("Sensor primary",load(SENSOR)["primary"]["overall"])


def grade():
    from .audit import grade as external
    sensor_hash=digest(SENSOR)
    a=load(SENSOR)
    verify_authority(ROLE,load(LOCK)["authority"])
    check(a["forecasts"]==digest(LOCK) and a["reference"]==digest(STORE/"consensus.json") and
          len(a["rows"])==96,"Open assessment")
    data=[]
    for r in a["rows"]:
        result=external(r["slot"],r["seal"])
        data.append(dict(**r,physical=result["success"],object_only=result["object_only"],audit=result))
    def optical(k,rows):
        pairs=[("s" if r["object_only"] else "m")+r["calls"][k] for r in rows if r["audit"]["scored"]]
        return dict(n=len(pairs),matrix=dict(Counter(pairs)),credit=sum(r["credits"][k] is True for r in rows),
            false_credit=sum(r["credits"][k] is True and not r["physical"] for r in rows))
    scores={k:dict(raw=optical(k,data),eligible=optical(k,[r for r in data if r["eligible"]])) for k in ARMS}
    check(sensor_hash==digest(SENSOR),"Sensor drift")
    once(EXTERNAL,dict(sensor=sensor_hash,source=digest(HERE/"height_analysis.py"),rows=data,
          scored_ns=time.time_ns(),summary=summary(data,"physical"),instruments=scores))
    print(load(EXTERNAL)["summary"]["overall"],scores["inspector"])


if __name__=="__main__":
    cv2.setNumThreads(1)
    if len(sys.argv)==2 and sys.argv[1]=="score":
        grade()
    elif len(sys.argv)==3 and sys.argv[1]=="blind":
        sensor(sys.argv[2])
    else:
        raise ValueError("Expected blind votes or score")
