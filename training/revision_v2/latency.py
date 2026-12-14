"""Audit controller-independent planning latency after score closure, with CUDA fences."""
import time
import torch
import cv2
import numpy as np
from .contracts import OUT,REPORT,check,load,digest,DEST
from .bundle import encode,load_core,read_context,mean_decision
from .compact import validate
from .features import dino
from .choice import NAME,issued
from .cohorts import locked,receipt
from .planner import Initial,CorePlanner
from .planning_worker import PANEL,packet
from .start_audit import start_only


def stamp():
    torch.cuda.synchronize()
    return time.monotonic_ns()


def quantiles(times):
    ms=np.array(times)/1.e6
    return dict(n=len(ms),p50=float(np.median(ms)),p95=float(np.quantile(ms,.95)),max=float(ms.max()))


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    check((REPORT/"planner-replay.json").is_file(),"Close release replay first")
    config=locked(NAME)
    desc=config["description"]
    seeds=desc["seeds"]
    torch.cuda.reset_peak_memory_stats()
    net=dino()
    actors=[load_core(validate(s),"cuda") for s in seeds]
    observed=torch.cuda.memory_allocated()
    native=actors[0][0]["base"].grasp.actor
    planners=[CorePlanner(m["base"],m["forecast"],m["score"]) for m,_,_ in actors]
    unique={}
    for r in config["rows"]:
        unique.setdefault(r["match"],r)
    cases=[]
    for row in unique.values():
        d=load(issued(row))
        x=start_only(OUT/"slots"/row["slot"])
        check(digest(packet(x))==d["observation"],"Changed reset")
        cases.append((row["slot"],x,d["decisions"]["core"]))
    windows=[]
    for slot,x,expected in [cases[0],*cases]:
        t0=stamp()
        e=encode(x,native,net)
        ref=e["x"]
        goal=ref.new_tensor(DEST)
        norm=ref.new_tensor(np.stack([a.normalized() for a in PANEL]))
        requests=[Initial(ref,e["frame"],e["pooled"],m["fixture"](e["nest"][None])[0]) for m,_,_ in actors]
        t1=stamp()
        contexts=[read_context(b["forecast"],e["key"],norm,goal,desc["cutoff"])[0] for _,b,_ in actors]
        t2=stamp()
        result=[p.decide(s,PANEL,c) for p,s,c in zip(planners,requests,contexts,strict=True)]
        t3=stamp()
        calculated=mean_decision([dict(core=r["utility"]) for r in result])["core"]
        t4=stamp()
        check(calculated==expected,"Profiled plan differs from sealed choice")
        windows.append(dict(slot=slot,encode=t1-t0,memory=t2-t1,roll_and_score=t3-t2,
                          aggregate=t4-t3,total=t4-t0))
    timed=windows[1:]
    metrics={k:quantiles([r[k] for r in timed]) for k in timed[0] if k!="slot"}
    receipt(REPORT/"profile.json",dict(replay=digest(REPORT/"planner-replay.json"),
               core_only=True,simulator=False,first_warmup=windows[0],samples=timed,ms=metrics,
               seeds=seeds,batch=len(PANEL),skill_steps=3,explicit_candidate_steps=3*3*len(PANEL)*len(seeds),
               backbone_parameters=sum(p.numel() for p in net.parameters()),
               full_loaded_allocated_bytes=observed,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
               peak_reserved_bytes=torch.cuda.max_memory_reserved(),device=torch.cuda.get_device_name()))
    print(metrics,flush=True)


if __name__=="__main__":
    run()
