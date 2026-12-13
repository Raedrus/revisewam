"""Benchmark incremental G paths on past, eligible practice crops after execution."""
import time
import numpy as np
import torch
from .protocol import (OUT,FIT,REPORT,ROOT,RIDGE,RETRIEVE,COMMANDS,read,require,verify,checked,write)
from .adapters import design,neighbors,dino,coord,fingerprint
from .guard import no_files
from .rank import load_locked
from .fit import packet
from .sensors import table


def measure(fn):
    timings=[]
    for i in range(35):
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        if i>=5:
            timings.append((time.perf_counter_ns()-start)/1e6)
    return dict(median_ms=float(np.median(timings)),p90_ms=float(np.percentile(timings,90)))


@torch.no_grad()
def main():
    checked()
    verify(ROOT,read(OUT/"evaluated.json"))
    verify(FIT,read(FIT/"input.json"))
    panel,net,banks=load_locked()
    fits=read(FIT/"fits.json")
    samples=packet(12)
    ws,wr=samples["ws"][24],samples["wr"][24]
    data=[]
    with no_files():
        for seed in range(3):
            donor=[banks[seed,c] for c in COMMANDS]
            g0=[torch.tensor(b["reuse"][0],dtype=torch.float32) for b in donor]
            for arm in (*RIDGE,*RETRIEVE):
                solves=[row["solves"][arm] for row in fits["arms"] if row["seed"]==seed] if arm in RIDGE else []
                def run():
                    if arm in RETRIEVE:
                        key=dino(net,ws,wr)
                        n=24 if arm=="archive_knn" else 30
                        label="reuse" if arm=="reuse_forecast" else "values"
                        return [torch.tensor(neighbors(key,b["keys"][:n],b[label][:n])[0],
                                dtype=torch.float32) for b in donor]
                    d=dino(net,ws,wr) if arm not in ("coord","bias") else None
                    c=coord(panel[seed],ws,wr) if arm=="coord" else None
                    x=design(arm,d,c)
                    return [base+torch.tensor(x@b[arm],dtype=torch.float32) for b,base in zip(donor,g0)]
                rows=solves[0]["n"] if solves else 24 if arm=="archive_knn" else 30
                weight=solves[0]["total_weight"] if solves else None
                data.append(dict(seed=seed,arm=arm,rows_per_command=rows,
                     dimension=solves[0]["dimension"] if solves else 12288,
                     coefficients=sum(x["parameters"] for x in solves),
                     total_weight=weight,effective_penalty=.1/weight if weight else None,
                     mean_edf_per_command=float(np.mean([x["edf"] for x in solves])) if solves else None,
                     payload_bytes=sum(x[arm].nbytes for x in donor) if solves else 3*rows*(12288+4)*8,
                     **measure(run)))
    require(fingerprint(panel,net)==read(FIT/"frozen.json"),"Benchmark drift")
    table("costs.csv",data)
    totals=dict(fit_s=fits["elapsed_s"],peak_torch_bytes=fits["allocated_bytes"],
        stored_bank_bytes=fits["artifact_bytes"],issue_s=read(OUT/"decisions.json")["issue_seconds"],
        warmup=5,repeats=30,endpoint="Two practice crops to three adjustments or retrieval codes. Shared v3 and Q excluded.")
    write(REPORT/"costs.json",totals)
    print(totals)


if __name__=="__main__":
    main()
