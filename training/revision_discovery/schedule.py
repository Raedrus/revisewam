"""Propose equal-cost active and random menus without dispatching simulator jobs."""
import csv
import json
import math
import random
from collections import defaultdict
from .data import REPORT, checked_save, require


def menus(rows,seed=476601,per_source=1):
    grouped=defaultdict(list)
    for row in rows:
        require(int(row["cost"])==4 and int(row["sessions"])>=2,"Unqualified preparation")
        require(math.isfinite(float(row["priority"])) and float(row["priority"])>=0,"Invalid acquisition score")
        grouped[row["source"]].append(row)
    rng=random.Random(seed)
    active,random_control=[],[]
    for source,options in sorted(grouped.items()):
        require(len(options)>=per_source,"Incomplete coverage")
        # Pair contrasts consume two preparations per replicate, including failures.
        active.extend(sorted(options,key=lambda x:-float(x["priority"]))[:per_source])
        random_control.extend(rng.sample(options,per_source))
    return dict(seed=seed,proposed_executions_per_arm=4*len(active),executed=0,
                active=active,coverage_balanced_random=random_control)


def main():
    with (REPORT/"menu.csv").open() as stream:
        rows=list(csv.DictReader(stream))
    require(rows,"No supported alternatives")
    out=menus(rows)
    checked_save(REPORT/"proposals.json",(json.dumps(out,sort_keys=True,indent=2)+"\n").encode())
    print(len(rows),"contrasts,",out["proposed_executions_per_arm"],"planned trials per arm")


if __name__=="__main__":
    main()
