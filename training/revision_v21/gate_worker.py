"""H2 inference worker. Receives exactly two RGB views and five joint samples."""
from pathlib import Path
from multiprocessing.connection import Connection
import hashlib
import json
import struct
import sys
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import check
from training.revision_v2.features import dino
from . import handoff,foreground
from .visibility import observed_hold

N=960*1280*3
WIRE=2*N+45*4
REPLY=struct.Struct("<b?dd")


def unpack(raw):
    check(type(raw) is bytes and len(raw)==WIRE,"Untrusted packet")
    frames=np.frombuffer(raw,np.uint8,count=2*N).reshape(2,960,1280,3)
    h=np.frombuffer(raw,"<f4",offset=2*N).reshape(5,9)
    check(np.isfinite(h).all(),"Nonfinite encoder")
    return frames[0],frames[1],h


@torch.inference_mode()
def predict(obs,net,models,meta):
    w,s,h=obs
    x=tuple(torch.cat([k],0) for k in handoff.tensors(net,[obs]))
    y=[m(*x) for m in models]
    def col(k):
        return torch.stack([p[k] for p in y]).cpu().numpy().astype(float)
    scale=np.asarray(meta["scale"])
    xyz=col("centre")*scale+np.asarray(meta["mean"])
    sd=np.sqrt(xyz.var(0)+np.mean((np.exp(col("logsd"))*scale)**2,axis=0))
    probability=lambda k:float((1/(1+np.exp(-np.clip(col(k),-50,50)))).mean(0)[0])
    z=dict(centre_mm=xyz.mean(0)[0].tolist(),sd_mm=sd[0].tolist(),held=probability("held"),visible=probability("visible"))
    cal=meta["calibration"]
    call=handoff.decision(h[-1],z,x[2][0].cpu().numpy(),cal)
    valid=observed_hold(w,s,h) is not None
    if call is True and not valid:
        call=None
    return REPLY.pack(-1 if call is None else int(call),valid,handoff.location(h[-1],z["centre_mm"]),
                      float(np.linalg.norm(z["sd_mm"])*cal["factor"]))


def main(fd):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    a=Connection(fd)
    net=dino()
    handoff.windows=foreground.windows
    raw=Path("cal.json").read_bytes()
    meta=json.loads(raw)
    check(set(meta)=={"mean","scale","calibration"},"Unexpected information")
    models=[]
    sha=hashlib.sha256(raw)
    for i in range(3):
        f=Path(str(i)+".pt")
        sha.update(f.read_bytes())
        m=handoff.MultiViewHandoff21(False)
        m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
        models.append(m.cuda().eval())
    def deny(event,args):
        if event in ("open","os.listdir","os.scandir","os.system","subprocess.Popen") or event.startswith("socket."):
            raise PermissionError(event)
    sys.addaudithook(deny)
    try:
        Path("cal.json").read_bytes()
    except PermissionError:
        pass
    else:
        raise ValueError("Unrestricted worker")
    a.send_bytes(sha.hexdigest().encode())
    while True:
        data=a.recv_bytes(WIRE)
        if not data:
            break
        a.send_bytes(predict(unpack(data),net,models,meta))
    a.close()
