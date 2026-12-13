"""Exploratory Euclidean comparisons within a frozen reader, after all grades."""
from math import dist
from .collect import OUT, HOLDS, verify, read, require
from .report import table
from .transfer import Matched


def neighbors():
    study=Matched()
    root=study.out
    verify(root,read(root/"evaluated.sha256.json"))
    verify(OUT,read(OUT/"score-lock.json"))
    verify(OUT/"development",read(OUT/"development/closed.json"))
    sliding=read(root/"readouts.json")["scores"]
    direct=read(OUT/"scores.json")["forecasts"]
    jobs=sorted(read(root/"results/rows.json"),key=lambda j:j["reset"])
    prepared={j["scene_id"]:j for j in read(OUT/"manifest.json")["stages"]["development"]}
    seated={r["trial"]:int(r["status"]=="seated") for r in read(OUT/"development/grade.json")["records"]}
    rows=[]
    for seed,panel in sorted(sliding.items()):
        for j in jobs:
            parent=prepared[j["matched_scene"]]
            require(j["reset_jitter"]==parent["reset_jitter"] and parent["fixture"]=="B","Unmatched reset")
            for i,h in enumerate((-12,12)):
                code=panel[j["branches"][str(h)]]["code"]
                same,other=[[dist(code,panel[k["branches"][str(cmd)]]["code"]) for k in jobs
                             if k["reset"]!=j["reset"]] for cmd in (h,-h)]
                distances={c:dist(code,direct[seed][parent["branches"][str(c)]]["code"]) for c in HOLDS}
                best=min(distances,key=distances.get)
                rows.append(dict(seed=seed,reset=j["reset"],command=h,seat=int(j["status"][i]=="seated"),
                    same=min(same),opposite=min(other),nearest=best,nearest_seat=seated[parent["branches"][str(best)]],
                    **{f"distance_{c}":v for c,v in distances.items()}))
    table("matched-neighbors.csv",rows)


if __name__=="__main__":
    neighbors()
