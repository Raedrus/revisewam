"""Independent unranked pair counting on the locked observations and grades."""
import csv
from itertools import combinations
import numpy as np
from .sensors import OUT, REPORT, BANKS, ROOT, verify, digest, require, read, write
from .grade import save_csv
from training.revision_discovery.data import checked_save


def fraction(a,b):
    delta = np.subtract.outer(a,b)
    return ((delta>0).sum() + .5*(delta==0).sum()) / delta.size


def run():
    verify(ROOT, read(OUT/"results-lock.json"))
    verify(OUT, read(OUT/"sensor-lock.json"))
    data = read(OUT/"sensors.json")
    rows = []
    for name, bank in BANKS.items():
        predictions = read(bank/"issued.json")
        grades = read(bank/"results/summary.json")["branches"]
        with (REPORT/f"{name}.csv").open() as f:
            group = list(csv.DictReader(f))
        for r in group:
            sid = r["scene"]
            branches = [e for e in grades if e["scene_id"]==sid]
            wins = sorted(e["command_mm"] for e in branches if e["status"]=="seated")
            require(len(branches)==3 and r["seated"]==(" ".join(map(str,wins)) or "none"), "Wrong winners")
            for model,path,arm in (("v3","panel","incumbent"), ("revised","forecasts","aware")):
                margins = []
                for seed in range(3):
                    scores = predictions[sid][path][str(seed)][arm]
                    weighted = dict(zip(scores["commands_mm"],scores["weighted"],strict=True))
                    require(int(r[f"{model}_pick_{seed}"]) == max(weighted, key=weighted.get), "Wrong choice")
                    margins.append(weighted[12]-weighted[32])
                require(float(r[model])==sum(margins)/3, "Wrong margin")
        rows.append([r for r in group if r["seated"] in ("12","32")])
    a,b = rows
    left,right = [[data["ids"].index(r["scene"]) for r in g] for g in rows]
    observed, fixed = [np.array([r["seated"]=="12" for r in g]) for g in rows]
    table = read(REPORT/"summary.json")["current"]
    order = [tuple(np.flatnonzero(observed))]
    order += [c for c in combinations(range(11),4) if c!=order[0]]
    require(len(order)==330 and len(table)==24, "Incomplete assignments")
    checks = []
    for test in table:
        key, metric = test["feature"],test["metric"]
        if key in data["distances"]:
            d = np.array(data["distances"][key])
            pairs = np.triu_indices(11,1)
            within = d[np.ix_(left,left)][pairs]
            cross = d[np.ix_(left,right)]
            shares = np.array([fixed[row==min(row)].mean() for row in cross])
            if key=="dino":
                require(all((row==min(row)).sum()==1 for row in cross), "Ambiguous DINO neighbor")
                nearest = [dict(reset=r["reset"],winner=r["seated"],earlier=b[i]["reset"],
                                earlier_winner=b[i]["seated"],agree=r["seated"]==b[i]["seated"])
                           for r,i in zip(a,cross.argmin(1),strict=True)]
        else:
            x = np.array([float(r[key]) for r in a])
        vals = []
        for c in order:
            y = np.isin(np.arange(11),c)
            if metric=="distance_auc":
                diff = y[pairs[0]] != y[pairs[1]]
                val = fraction(within[diff],within[~diff])
            elif metric=="earlier_agreement":
                val = (shares[y].mean() + (1-shares[~y]).mean()) / 2
            else:
                val = fraction(x[y],x[~y])
                if metric=="absolute_auc_shift":
                    val = abs(val-.5)
            vals.append(val)
        require(abs(vals[0]-test["value"]) < 1e-12, "Discrepant statistic")
        arr = np.array(vals)
        checks.append((arr[:,None] >= arr[None,:]-1e-12).sum(0))
    minimum = np.min(checks,axis=0)
    for test, counts in zip(table,checks,strict=True):
        require(test["p"]==counts[0]/330 and test["adjusted"]==float((minimum<=counts[0]).mean()),
                "Permutation check failed")
    name, content = save_csv("dino-neighbors.csv",nearest)
    checked_save(REPORT/name,content)
    print("All 24 statistics and permutation tails verified. DINO agreements",sum(r["agree"] for r in nearest))


if __name__=="__main__":
    run()
