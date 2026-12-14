"""Resolve the reset-free batched reproduction discrepancy on closed commands."""
from contextlib import contextmanager
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import digest,check,load
from training.revision_v2.features import dino
from .contracts import HERE,OUT,REPORT,once
from .recurrent_precision import summarize
from .recurrent_probe import actor_bank,decode,sensor_features,read,packets,LOG,PandaFK
from .roles import schedule,ROLES


@contextmanager
def full_precision():
    # Local numeric convention only. Restore all process state on exit.
    previous=torch.get_float32_matmul_precision()
    original=torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32=False
        yield
    finally:
        torch.backends.cudnn.allow_tf32=original
        torch.set_float32_matmul_precision(previous)


@torch.inference_mode()
def run():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    record=load(REPORT/"place-screen.json")
    net=dino()
    fk=PandaFK().cuda()
    actors=actor_bank(record["decision"]["candidate"])[2]
    result=[]
    modes=("default","gru_full","all_full","native_gru")
    for r in schedule(ROLES[1]):
        if r["arm"]!=record["decision"]["candidate"]:
            continue
        path=OUT/"slots"/r["slot"]
        m=read(r,record["authority"])
        seq=[x for x in packets(path,*m) if x[0].stage==2]
        if not seq:
            continue
        log=np.fromfile(path/"motor.bin",dtype=LOG)
        target=log[log["stage"]==2]["target"]
        def inputs():
            return sensor_features([p[0] for p in seq],seq[0][1],actors[0],net,fk)
        def measure(data):
            return summarize(target,decode(actors,fk,data,True)[0])
        same=inputs()
        stats={"default":measure(same)}
        with full_precision():
            stats["gru_full"]=measure(same)
            stats["all_full"]=measure(inputs())
            with torch.backends.cudnn.flags(enabled=False,allow_tf32=False):
                stats["native_gru"]=measure(same)
        result.append(dict(slot=r["slot"],methods=stats))
        print("MATH",len(result),flush=True)
    totals={}
    for name in modes:
        v=[r["methods"][name] for r in result]
        totals[name]={k:sum(i[k] for i in v) for k in ("n","miss","changed_request")}
        totals[name].update({k:max(i[k] for i in v) for k in ("max_jaw_um","max_arm_urad")})
    check(totals["default"]==load(REPORT/"recurrent-precision.json")["totals"]["batch_gpu"],"Drift")
    once(REPORT/"recurrent-math.json",dict(code=digest(HERE/"math_mode.py"),torch=str(torch.__version__),
       cudnn=torch.backends.cudnn.version(),default_tf32=torch.backends.cudnn.allow_tf32,
       prior=digest(REPORT/"recurrent-precision.json"),totals=totals,rows=result))
    print(totals)


if __name__=="__main__":
    run()
