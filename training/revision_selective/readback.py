"""After-grade diagnostic only. Reconcile measured-hand rankings with release and seating."""
from .protocol import ROOT,OUT,REPORT,COMMANDS,REGIMES,read,verify,require
from .results import rows
from .sensors import table
from statistics import mean


def main():
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    require(read(REPORT/"independent.json")["exact"],"Incomplete grade")
    regimes={x["scene"]:x["regime"] for x in rows("routes")}
    subs=read(OUT/"substitutions.json")
    arms=read(OUT/"decisions.json")["scenes"]
    attempts=rows("attempts")
    data=[]
    for r in REGIMES:
        for i,c in enumerate(COMMANDS):
            tr=[x for x in attempts if regimes[x["scene"]]==r and int(x["command"])==c]
            require(len(tr)==24,"Missing alternatives")
            for s in ("0","1","2"):
                obs=[subs[x["scene"]][int(x["rep"])][s] for x in tr]
                require(len(obs)==24,"Incomplete observation")
                values=[x["weighted"][i] for x in obs]
                pred=[arms[x["scene"]]["arms"][s] for x in tr]
                data.append(dict(regime=r,command=c,seed=s,attempts=len(tr),
                    releases=sum(int(x["released"]) for x in tr),
                    seats=sum(int(x["seated"]) for x in tr),
                    partial=sum(x["status"]=="partial_seat" for x in tr),
                    measured_choice_count=sum(x["choices"]["weighted"]==c for x in obs),
                    measured_score=mean(values),transport=mean(x["transport"][i] for x in obs),
                    v3_score=mean(x["v3"]["weighted"][i] for x in pred),
                    retrieved_score=mean(x["matched_knn"]["weighted"][i] for x in pred),
                    selected_score=mean(x["selector"]["weighted"][i] for x in pred)))
    table("measured-vs-executed.csv",data)
    print("Descriptive comparison sealed for all 63 groups")


if __name__=="__main__":
    main()
