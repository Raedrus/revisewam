"""Post hoc development sensitivity. No change to the locked recommendations."""
import csv
from tools.routing_audit import save
from training.revision_routing.fit import OUT,REPORT,read,verify,require
from training.revision_routing.benchmark import aggregate,propose


def run():
    verify(OUT,read(OUT/"selection.json"))
    with (REPORT/"edge-archive.csv").open() as f:
        archive=list(csv.DictReader(f))
    by_key={(r["scene"],int(r["seed"])):r for r in archive}
    require(len(by_key)==len(archive)==57*3,"Duplicate starts")
    result={}
    for group,name in (("left","natural"),("right","past")):
        records=[r for r in read(OUT/(name+".json")) if r["case"]=="current"]
        old,blocks=aggregate(records,"current")
        baseline=propose(blocks)
        require(baseline["route"]==("keep" if group=="right" else "unresolved"),"Original route drift")
        for r in records:
            row=by_key[r["scene"],r["seed"]]
            require(row["side"]==group and int(row["old"])==r["choices"]["keep"] and
                    int(row["opportunity"])==r["available"],"Mismatched row")
            r["choices"]["forecast"]=int(row["new"])
            r["hits"]["forecast"]=int(row["new"]) in r["winners"]
            require(int(row["corrected"])==r["hits"]["forecast"],"Wrong label")
        revised,blocks=aggregate(records,"current")
        result[group]=dict(initial=baseline["route"],modified=propose(blocks),
                           original=old,with_authored_comparator=revised)
        print(group,baseline["route"],result[group]["modified"]["route"],revised["scores"]["forecast"])
    save("sensitivity.json",result)


if __name__=="__main__":
    run()
