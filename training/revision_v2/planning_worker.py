"""Sensor-only process for a fixed three-goal selection panel."""
import sys
import time
import struct
from pathlib import Path
import os
from multiprocessing.connection import Connection
import numpy as np
import torch
import cv2
from .bundle import Start,load_core,encode,scores,mean_decision
from .contracts import GOALS,PickupV2,check,digest,serial
from .features import dino
from .targets import weights_digest

RGB=960*1280*3
SIZE=2*RGB+54*4
PANEL=tuple(PickupV2(*p) for p in GOALS[:3])


def packet(s):
    check(type(s) is Start,"Pre-contact data required")
    return b"".join(x.tobytes() for x in (s.workspace,s.wrist,s.measured,s.previous))


def receive(b):
    check(len(b)==SIZE,"Unexpected observation payload")
    rgb=np.frombuffer(b,dtype=np.uint8,count=2*RGB).copy().reshape(2,960,1280,3)
    q=np.frombuffer(b,dtype="<f4",count=54,offset=2*RGB).copy()
    return Start(rgb[0],rgb[1],q[:45].reshape(5,9),q[45:])


def plain(v):
    if isinstance(v,torch.Tensor):
        check(torch.isfinite(v).all(),"Nonfinite forecast")
        return v.tolist()
    if isinstance(v,dict):
        return {k:plain(val) for k,val in v.items()}
    if isinstance(v,(tuple,list)):
        return [plain(val) for val in v]
    if type(v) is PickupV2:
        return [v.x,v.z]
    return v


@torch.inference_mode()
def infer(data,ensemble,net,cutoff):
    started=time.monotonic_ns()
    sensor=receive(data)
    actor=ensemble[0][0]["base"].grasp.actor
    initial=encode(sensor,actor,net)
    estimates,plans,donors=[],[],[]
    for model,memory,meta in ensemble:
        p,y,used=scores(model,memory,initial,PANEL,cutoff)
        estimates.append(p)
        plans.append(y)
        donors.append(used)
    output=mean_decision(estimates)
    for i in range(3):
        output["constant_"+str(i)]=dict(index=i)
    torch.cuda.synchronize()
    elapsed=time.monotonic_ns()-started
    return dict(observation=digest(data),goals=[[x.x,x.z] for x in PANEL],
        models=[x[2]["signature"] for x in ensemble],decisions=output,trace=plain(plans),support=donors,
        inference_ns=elapsed)


def guard(event,args):
    if event in ("open","subprocess.Popen","os.system","socket.connect","os.listdir","os.scandir"):
        raise PermissionError("Planning worker is read-isolated")
    if event=="import" and any(args[0].startswith(k) for k in ("isaaclab","omni","training.rack_skills",
        "training.revision_v2.evaluate","training.revision_v2.demonstrator","training.revision_v2.visual_judge")):
        raise PermissionError("Forbidden planning import")


def worker(fd,folder,cutoff,seeds):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    channel=Connection(fd)
    net=dino()
    loaded=[load_core(folder/str(seed),"cuda") for seed in seeds]
    check(len({m[2]["actor"] for m in loaded})==1,"Mixed actor ensemble")
    for k in ("grasp","carry","place"):
        enc=[(m["score"].place if k=="place" else getattr(m["base"],k)).actor for m,_,_ in loaded]
        check(len(set(weights_digest(a) for a in enc))==1,"Actor mismatch")
    check(not any(name in sys.modules for name in ("training.rack_skills","isaaclab",
        "training.revision_v2.evaluate","training.revision_v2.visual_judge")),"Privileged module")
    # Materialize the CUDA libraries before read isolation. No observations have been sent.
    with torch.inference_mode():
        torch.linalg.solve(torch.eye(6,device="cuda"),torch.ones(6,7,device="cuda"))
        net.forward_features(torch.zeros(2,3,224,224,device="cuda"))
    sys.addaudithook(guard)
    channel.send_bytes(serial([m[2]["signature"] for m in loaded]))
    while True:
        try:
            b=channel.recv_bytes(SIZE)
        except EOFError:
            return
        if not b:
            return
        channel.send_bytes(serial(infer(b,loaded,net,cutoff)))


if __name__=="__main__":
    worker(int(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),[int(s) for s in sys.argv[4:]])
    os._exit(0)
