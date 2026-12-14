"""Reporting sink for the paired skill controls. Excluded from policy gates."""
from .contracts import OUT,REPORT,load,check,digest
from .cohorts import receipt
from .grade import score
from .replay import unpack
from .skill_audit import opening_log


def summary():
    path=REPORT/"skill-controls.json"
    r=load(path)
    check((REPORT/"actor-qualified.json").exists(),"Close behavior checks first")
    graded=score(path.name)
    refs={}
    judged=[]
    for rec,v in zip(r["rows"],graded["rows"],strict=True):
        check(rec["slot"]==v["slot"],"Incorrect join")
        k=(rec["draw"],rec["layout"],tuple(rec["goal"]))
        obs=opening_log(unpack(OUT/"slots"/v["slot"]/"motion.npz"))
        if rec["arm"]=="selected":
            refs[k]=v["success"]
        judged.append((k,rec["arm"],v,obs))
    arms={}
    for arm,metrics in r["arms"].items():
        all_cases=[(k,v,ob) for k,label,v,ob in judged if label==arm]
        check(len(all_cases)==16 and {k for k,_,_ in all_cases}==set(refs),"Matched panel")
        won=sum(refs[k] and not v["success"] for k,v,_ in all_cases)
        lost=sum(not refs[k] and v["success"] for k,v,_ in all_cases)
        physical=sum(v["success"] for k,v,_ in all_cases)
        held=sum(x["held_open"] is True for k,v,x in all_cases)
        delta=[sum(int(refs[k])-int(v["success"]) for k,v,x in all_cases if k[0]==draw)
               for draw in (0,1)]
        arms[arm]=dict(attempts=len(all_cases),physical=physical,held_open=held,
              gained_by_selected=won,lost_by_selected=lost,physical_net_by_draw=delta,**metrics)
    receipt(REPORT/"audit_only/skill-comparison.json",dict(source=digest(path),
            physical=digest(REPORT/"audit_only/skill-controls.json"),arms=arms))
    for arm,v in arms.items():
        print(arm,*[v[k] for k in ("lift","arrival","opening","withdrawn","task","physical",
                   "gained_by_selected","lost_by_selected","physical_net_by_draw")])


if __name__=="__main__":
    summary()
