"""Recount decisions and individual gains from command-level evidence."""
import csv
import json
from collections import Counter
from statistics import mean
from training.revision_discovery.data import checked_save
from training.revision_study.contracts import COMMANDS
from .evaluate import CANDIDATES,SETS,PARENTS,table
from .features import REPORT,PARENT,OUT,read,verify,require,check_parents


def rows(folder,name):
    with (folder/name).open() as stream:
        return list(csv.DictReader(stream))


def run():
    check_parents()
    verify(OUT,read(OUT/"fit.json"))
    scores = rows(REPORT,"choices.csv")
    metrics = rows(REPORT,"metrics.csv")
    index = {(r["scene"],r["seed"],r["mode"]):r for r in scores}
    require(len(index)==len(scores)==3420,"Missing or duplicate comparison")
    outcomes = {}
    for group in (*SETS,*PARENTS):
        study = SETS[group][0]() if group in SETS else None
        if study is None:
            from training.revision_qualification.protocol import Study
            study = Study(group)
        p = study.out
        verify(p,{"closed.json":SETS[group][-1] if group in SETS else PARENTS[group]})
        verify(p,{"evaluated.sha256.json":read(p/"closed.json")["evaluation"]})
        verify(p,read(p/"evaluated.sha256.json"))
        for job in read(p/"results/rows.json"):
            outcomes[job["scene_id"]] = (group,job["status"])
    require(len(outcomes)==84,"Overlapping starts")
    for row in scores:
        group,status = outcomes[row["scene"]]
        rank = [float(row[k]) for k in ("minus12","plus12","plus32")]
        i = rank.index(max(rank))
        require(group==row["cohort"] and int(row["choice"])==COMMANDS[i] and
                int(row["hit"])==(status[i]=="seated") and int(row["available"])==("seated" in status) and
                row["v3_hit"]==index[row["scene"],row["seed"],"v3"]["hit"],"Winner drift")
    for row in rows(PARENT,"choices.csv"):
        if row["mode"] in ("v3","standard"):
            require(row["choice"]==index[row["scene"],row["seed"],row["mode"]]["choice"],"Parent mismatch")
    summary = []
    for mode in ("v3","standard",*CANDIDATES):
        sub = [x for x in scores if x["mode"]==mode]
        def by_seed(predicate):
            return [sum(int(predicate(x)) for x in sub if x["seed"]==seed) for seed in "012"]
        def avg(group,col):
            return mean(float(x[col]) for x in metrics if x["cohort"]==group and x["mode"]==mode)
        require(by_seed(lambda x:1)==[84]*3 and by_seed(lambda x:x["available"])==[57]*3,"Bad cohort")
        rec = dict(mode=mode,dev_mse=avg("development","mse"),alignment_mse=avg("alignment","mse"),
                   gain_pct=100*(1-avg("alignment","delta_error")),mean_change=avg("alignment","predicted_change"))
        for label,fn in (("hit",lambda x:x["hit"]),("gain",lambda x:x["hit"]>x["v3_hit"]),
                         ("loss",lambda x:x["hit"]<x["v3_hit"])):
            rec[label]="/".join(map(str,by_seed(fn)))
        summary.append(rec)
    table("summary",summary)
    stability = rows(REPORT,"deletions.csv")
    require(len(stability)==len({(r["scene"],r["seed"],r["mode"],r["omit"]) for r in stability})==4536,
            "Deletion count mismatch")
    counts = Counter()
    for r in stability:
        key = (r["scene"],r["seed"],r["mode"])
        winner = int(r["choice"])
        status = outcomes[r["scene"]][1]
        require(int(r["hit"])==(status[COMMANDS.index(winner)]=="seated") and
                r["full"]==index[key]["choice"],"Sensitivity mismatch")
        counts[(r["mode"],r["seed"],r["omit"])] += int(r["hit"])
    require(all(n==counts[m,s,"full"] for (m,s,d),n in counts.items()),"Unstable total")
    print("Validated 84 starts, 3420 model choices, 4536 sensitivity choices.")


if __name__=="__main__":
    run()
