"""Retired audit in isolation. No fitted probe, operating threshold or policy export."""
from collections import Counter
from training.revision_adaptation.protocol import (ROOT,REPORT as OLD,FIT,COMMANDS,
                                                    read,require,verify,ledger,write)
import csv
HERE=ROOT/"reports/revision-selective-20261213"


def rows(name):
    with (OLD/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    verify(ROOT,ledger(HERE/"design.sha256"))
    verify(ROOT,ledger(HERE/"parent-v1.29.sha256"))
    verify(FIT,read(FIT/"artifacts.json"))
    donors=[x for x in rows("donors") if x["arm"]=="matched_knn" and x["seed"]=="0" and x["command"]=="12"]
    # Single start per draw and layout. Fixed, already published metric. No optimization.
    desc={}
    for layout in ("IO_16","OI_16","IO_4"):
        vals={int(x["draw"]):float(x["min_squared"]) for x in donors if x["regime"]==layout}
        require(len(vals)==8 and all(float(x["practice_weight"])==1 for x in donors if x["regime"]==layout),"Source mismatch")
        desc[layout]=vals
    comparisons={k:sum(desc["IO_4"][d]>desc[k][d] for d in desc[k]) for k in ("IO_16","OI_16")}
    ranges={k:[min(v.values()),max(v.values())] for k,v in desc.items()}
    groups={j["trial_id"]:j for sess in read(ROOT/"outputs/pool-a-v1/audit/jobs.json") for j in sess["jobs"]}
    hist=read(FIT.parent/"practice/verification.json")["ids"]
    labels={}
    for row in read(FIT/"fits.json")["arms"]:
        counts=Counter()
        c=row["command"]
        for assignments in row["assignments"]:
            for idx,w,_ in assignments:
                record=groups[hist[str(c)][idx]]
                require(idx<24 and record["grasp_offset_mm"]==c and record["side"]=="right","Crossed command")
                counts[record["stop_condition"]]+=w
        labels[f'{row["seed"]}/{c}']=dict(counts)
    totals={f'{x["arm"]}/{x["regime"]}/{x["seed"]}':[int(x[k]) for k in ("hits","gains","losses","changes")]
           for x in rows("totals") if x["arm"] in ("primary","matched_knn","v3")}
    changes=rows("changes")
    result=dict(descriptive_only=True,paired_larger=comparisons,squared_distance=ranges,
        same_command_reuse=labels,retention=totals,
        reuse_diff=sum(t["matched_knn"]!=t["reuse_forecast"] for t in changes))
    write(HERE/"retired-audit.json",result)
    print(ranges,comparisons,labels,result["reuse_diff"])
    for name in ("IO_free","OI_free","IO_close","IO_16","OI_16","IO_4"):
        print(name,*[totals[f"{k}/{name}/0"] for k in ("v3","primary","matched_knn")])
if __name__=="__main__":
    main()
