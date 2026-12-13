"""Independent checks of chronology, confusion counts and the exact rank tail."""
from itertools import combinations
from math import comb
import csv
import numpy as np
from scipy.stats import rankdata
from .study import REPORT, OUT, read, require, verify
from training.revision_discovery.data import checked_save
import json


def check():
    summary = read(REPORT/"summary.json")
    verify(OUT, read(OUT/"measurement-lock.json"))
    verify(OUT, read(OUT/"evaluated.sha256.json"))
    with (REPORT/"primary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    jobs = read(OUT/"manifest.json")["scenes"]
    require(len(rows) == len(jobs) == 24, "Wrong population")
    by_trial = {j["branches"]["32"]: j for j in jobs}
    require(set(by_trial) == {r["trial"] for r in rows}, "Unexpected primary trial")
    checks = {"capture":0, "execute":0}
    for file in (OUT/"logs").glob("*.json"):
        run = read(file)
        require(run["returncode"] == 0, "Failed execution")
        checks[run["phase"]] += 1
    require(checks == dict(capture=24, execute=24), "Unexpected runs")
    chronology = [OUT/f for f in ("precommit.sha256.json", "lock.json", "decisions.sha256.json",
                  "replayed.json", "before-grades.json", "measurement-lock.json")]
    chronology += [REPORT/"sensor-seal.sha256", OUT/"results/rows.json", OUT/"closed.json"]
    times = [p.stat().st_mtime_ns for p in chronology]
    # Only the original local workspace preserves host write times across the run.
    require(times == sorted(times), "Unexpected on-disk publication order")
    for j in jobs:
        for tid in j["branches"].values():
            trace = read(OUT/"audit/instrumentation"/tid/"trace.json")
            require(times[3] <= trace["start_ns"] < trace["end_ns"] <= times[4], "Motion window")
            path = OUT/"signals"/f"{tid}.json"
            if path.exists():
                live = read(path)
                require(trace["frames"][2]["host_ns"] < live["host_ns"] < trace["frames"][3]["host_ns"],
                        "Signal outside PLACE and settlement window")
    for r in rows:
        require(int(r["reset"]) == by_trial[r["trial"]]["reset"]+1, "Incorrect reset")
        verdict = read(OUT/"audit/trials"/r["trial"]/"ground-truth.json")["verdict"]
        require(verdict["status"] == r["grade"], "Wrong terminal grade")
    subset = [r for r in rows if r["available"] == r["released"] == "True"]
    x = np.array([float(r["xy_mm"]) for r in subset])
    y = np.array([r["grade"] != "seated" for r in subset], dtype=bool)
    confusion = dict(tp=int(sum((x>=.35)&y)), fp=int(sum((x>=.35)&~y)),
                     tn=int(sum((x<.35)&~y)), fn=int(sum((x<.35)&y)))
    require(all(summary[k] == v for k,v in confusion.items()), "Threshold counts differ")
    stats = dict(records=len(subset), logs=checks, **confusion)
    if 0 < sum(y) < len(y):
        m = int(sum(y))
        delta = x[y,None]-x[~y][None,:]
        auc = float(((delta>0).sum() + .5*(delta==0).sum()) / delta.size)
        ranks = rankdata(x).tolist()
        obs = sum(v for v, bad in zip(ranks,y) if bad)
        tail = sum(sum(t) >= obs for t in combinations(ranks, m))
        total = comb(len(y), m)
        require(auc == summary["auc"] and tail/total == summary["p"], "Permutation discrepancy")
        stats.update(auc=auc, tail=tail, assignments=total)
    checked_save(REPORT/"independent.json", (json.dumps(stats, indent=2, sort_keys=True)+"\n").encode())
    print(stats)


if __name__ == "__main__":
    check()
