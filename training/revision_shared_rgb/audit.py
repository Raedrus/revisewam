"""Independent count readback and descriptive failure checks after scoring."""
import csv
from collections import Counter
from .protocol import ROOT,OUT,REPORT,MODES,COMMANDS,read,require,verify,checked
from .sensors import store,table
from training.revision_io_step90.endpoints import LIMIT


def audit():
    spec=checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(ROOT,read(OUT/"measurements.json"))
    with (REPORT/"attempts.csv").open() as f:
        rows={x["trial"]:x for x in csv.DictReader(f)}
    decisions=read(OUT/"decisions.json")["scenes"]
    summary=read(REPORT/"summary.json")
    require(len(rows)==216,"Trial count")
    result={}
    detail=[]
    for m in MODES:
        seats=Counter()
        matrix={}
        rechecks=Counter()
        for j in spec["scenes"]:
            rank=decisions[j["scene_id"]]
            chosen={s:COMMANDS[z.index(max(z))] for s,z in rank["scores"].items()}
            require(chosen==rank["choices"] and len(set(chosen.values()))==1,"Seed disagreement")
            choice=chosen["0"]
            for job in j["jobs"]:
                if job["mode"]!=m:
                    continue
                x=rows[job["trial"]]
                grade=read(OUT/"audit/trials"/job["trial"]/"ground-truth.json")["verdict"]["status"]
                require(grade==x["status"] and int(x["seated"])==int(grade=="seated"),"Grade")
                k=(j["reset"],job["rep"])
                matrix.setdefault(k,{})[job["command"]]=grade=="seated"
                if j["layout"]=="IO" and job["command"]==32 and int(x["released"]):
                    warned=float(x["step90_mm"])>=LIMIT
                    rechecks[("warned_" if warned else "clear_")+grade]+=1
                if job["command"]==choice:
                    stage=grade if int(x["released"]) else "withheld"
                    seats[stage]+=1
                    detail.append(dict(condition=j["reset"]+1,repeat=job["rep"]+1,mode=m,trial=job["trial"],
                            layout=j["layout"],chosen=choice,result=stage,
                            **{f"rank_{s}":max(z) for s,z in rank["scores"].items()}))
        require(len(matrix)==36 and all(set(v)==set(COMMANDS) for v in matrix.values()),"Menu")
        empty=sum(not any(v.values()) for v in matrix.values())
        variable=sum(len({matrix[i,k][c] for k in range(3)})>1 for i in range(12) for c in COMMANDS)
        change=sum(len({tuple(matrix[i,k][c] for c in COMMANDS) for k in range(3)})>1 for i in range(12))
        a=summary[m]
        require((empty,variable,change)==(a["empty"],a["variable_groups"],a["variable_sets"]),"Group counts")
        require(all(seats["seated"]==v["seats"] and v["rescuable"]==36-empty-v["seats"]
                    for v in a["v3"]),"First choice counts")
        for row in detail:
            if row["mode"]==m:
                opts=matrix[row["condition"]-1,row["repeat"]-1]
                row["winners"]=" ".join(str(c) for c in COMMANDS if opts[c]) or "none"
        result[m]=dict(chosen=dict(seats),right_io_released_plus32=dict(rechecks),warning_mm=LIMIT,
                       hindsight=36-empty)
    table("selected.csv",detail)
    store(REPORT/"audit.json",result)
    print(result)


if __name__=="__main__":
    audit()
