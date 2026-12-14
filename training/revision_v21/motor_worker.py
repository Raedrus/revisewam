"""Isolated policy worker. It has no simulator, teacher, evaluator, dataset or grade."""
from multiprocessing.connection import Connection
from pathlib import Path
import sys
import os
import cv2
import torch
import numpy as np
from training.revision_v2.contracts import ControlV2, check, digest, load, verify
from training.revision_v2.policy import ClosedLoop, unpack, LENGTH, tensor
from training.revision_v2.features import robot, vision
from .actors import PlaceActor21, LEARNED, decode_jaw
from .events import OpeningMemory

# Fresh proposed chunk + event logits + each seed's latent, mode logits and confirmed bit.
FLOATS=64+24+3*64+3*24+1
ARMS=("P0",*LEARNED,"P5")


class Motor:
    def __init__(self,base,weights):
        self.old=ClosedLoop(base)
        hashes=load(weights/"bundle.json")
        verify(weights,hashes)
        self.models={a:[] for a in LEARNED}
        for name in sorted(hashes):
            arm=name.split("-")[0]
            model=PlaceActor21(arm)
            model.load_state_dict(torch.load(weights/name,map_location="cpu",weights_only=True))
            self.models[arm].append(model.eval().requires_grad_(False).cuda())
        check(all(len(v)==3 for v in self.models.values()),"Exactly three fits per arm")
        self.arm=None
        self.tick=-1

    @torch.inference_mode()
    def step(self,p,pix,arm):
        if p.tick==0:
            check(p.stage==0,"Motor screen starts at GRASP")
            self.arm=arm
            self.tick=-1
            self.stage=-1
            self.memory=OpeningMemory()
        check(self.arm==arm and self.tick+1==p.tick,"Changed policy or missing input")
        first=self.stage!=p.stage
        check(not first or (self.stage+1==p.stage and p.observed==p.tick),"Incorrect boundary")
        self.stage=p.stage
        self.tick=p.tick
        if p.stage==2 and not first:
            self.memory.step(p.q[-2,7:].sum(dtype=np.float64),p.previous[7:].sum(dtype=np.float64),
                             p.q[-1,7:].sum(dtype=np.float64))
        out=np.zeros(FLOATS,np.float32)
        out[-1]=self.memory.opened_once
        if p.stage!=2 or arm=="P0":
            out[:152]=self.old.step(p,pix)
            return out
        models=self.models["P3" if arm=="P5" else arm]
        pos,_,inv=robot(p.q[-1])
        if first:
            self.prior=pos
            self.goal=tensor(p.goal)[None]
            self.h=[None]*3
            self.ctx=models[0].context(tensor(pix)[None],tensor(pos)[None],self.goal)
        if p.observed==p.tick:
            desc,spatial=vision(self.old.net,np.stack((p.workspace,p.wrist))[None])
            # Encoder parameters are identical and frozen across the three members.
            self.view=models[0].encode_vision(tensor(desc),tensor(spatial))
        inputs=(tensor(p.q[-1])[None,None],tensor(p.previous)[None,None],
                tensor(pos)[None,None],tensor(pos-self.prior)[None,None],tensor(p.q[-1]-p.q[-2])[None,None],
                tensor([[p.tick-p.observed]]),self.view[:,None],self.ctx[:,None],tensor([[float(out[-1])]]))
        self.prior=pos
        chunks,events,states,modes=[],[],[],[]
        inv=tensor(inv)[None]
        for i,model in enumerate(models):
            b,self.h[i]=model.observe(*inputs,self.h[i])
            chunk,evt,logits=model.decode(b[:,0],self.goal,inv)
            chunks.append(chunk)
            events.append(evt)
            states.append(b)
            if logits is not None:
                modes.append(logits)
        action=torch.stack(chunks).mean(0)
        scores=torch.stack(events).mean(0)
        if modes:
            action[...,7]=decode_jaw(torch.stack(modes).mean(0))
        values=torch.cat([action.flatten(),scores.flatten(),*(b.flatten() for b in states),
                          *(m.flatten() for m in modes)])
        out[:len(values)]=values.cpu().numpy()
        return out


def worker(fd,base,weights):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    channel=Connection(fd)
    model=Motor(base,weights)
    key=digest(weights/"bundle.json")
    for arm in ARMS:
        for t,s in enumerate((0,1,2,2)):
            v=np.zeros((128,128,3),np.uint8)
            p=ControlV2(np.zeros((5,9),np.float32),np.zeros(9,np.float32),v,v,t,t,s,
                        np.zeros(3 if s else 6,np.float32))
            model.step(p,np.zeros(7,np.float32),arm)
    forbidden=("training.rack_skills","training.revision_v2.demonstrator","training.revision_v2.evaluate",
               "training.revision_v2.visual_judge","training.revision_v21.corrections","isaaclab","sim.scene")
    check(not set(forbidden).intersection(sys.modules),"Forbidden import")
    def deny(evt,args):
        if evt in ("open","subprocess.Popen","os.system","socket.connect","os.listdir","os.scandir"):
            raise PermissionError("No worker file or network access")
        if evt=="import" and args[0] in forbidden:
            raise PermissionError("No external policy code")
    sys.addaudithook(deny)
    channel.send_bytes(key.encode())
    while True:
        buf=channel.recv_bytes(LENGTH+1)
        if not buf:
            return
        check(len(buf)==LENGTH+1 and buf[0]<len(ARMS),"Wire length")
        p,pix=unpack(buf[1:])
        channel.send_bytes(model.step(p,pix,ARMS[buf[0]]).tobytes())


if __name__=="__main__":
    worker(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
    os._exit(0)
