"""Sealed process for one learned policy bundle. No dataset, simulator or task routines."""
import sys
from multiprocessing.connection import Connection
import struct
from pathlib import Path
import cv2
import numpy as np
import torch
from .actors import SkillActor
from .contracts import HERE,SKILLS,ControlV2,check,verify,digest,load,array
from .features import robot,dino,vision
from .actuator import dispatch,event

HEADER=struct.Struct("<iiB")
# q[5,9], previous[9], 6 goal values (last 3 padded for post-grasp), boundary appearance[7].
FLOATS=45+9+6+7
LENGTH=HEADER.size+4*FLOATS+2*128*128*3


def pack(p,entry_pixels):
    check(type(p) is ControlV2,"Unexpected packet")
    array(entry_pixels,(7,))
    goal=np.zeros(6,np.float32)
    goal[:len(p.goal)]=p.goal
    header=HEADER.pack(p.tick,p.observed,p.stage)
    return b"".join([header,p.q.tobytes(),p.previous.tobytes(),goal.tobytes(),
                     entry_pixels.tobytes(),p.wrist.tobytes(),p.workspace.tobytes()])


def unpack(data):
    check(len(data)==LENGTH,"Unexpected wire size")
    tick,observed,stage=HEADER.unpack_from(data)
    x=np.frombuffer(data,dtype="<f4",count=FLOATS,offset=HEADER.size).copy()
    v=np.frombuffer(data,dtype=np.uint8,offset=HEADER.size+4*FLOATS).reshape(2,128,128,3).copy()
    if stage:
        check(not x[57:60].any(),"Unexpected extra goal")
    p=ControlV2(x[:45].reshape(5,9),x[45:54],v[0],v[1],tick,observed,stage,x[54:57 if stage else 60])
    return p,array(x[60:],(7,))


def models(bundle,device="cuda"):
    check(bundle.name not in ("..","."),"Bundle")
    verify(bundle,load(bundle/"bundle.json"))
    fit=load(bundle/"fit.json")
    for name in ("actors.py","features.py","sensors.py","actuator.py"):
        check(fit["sources"][name]==digest(HERE/name),"Incompatible policy code")
    out=[]
    for i,k in enumerate(SKILLS):
        m=SkillActor(i)
        m.load_state_dict(torch.load(bundle/(k+".pt"),map_location="cpu",weights_only=True))
        out.append(m.requires_grad_(False).eval().to(device))
    return out


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32,device="cuda")


class ClosedLoop:
    def __init__(self,bundle):
        self.actor=models(bundle)
        self.net=dino()
        self.stage=-1
        self.tick=-1

    @torch.inference_mode()
    def step(self,p,pixel):
        stage=p.stage
        if stage==0 and p.tick==0:
            self.stage=-1
            self.tick=-1
        check(self.tick+1==p.tick,"Nonconsecutive tick")
        first=stage!=self.stage
        check(not first or stage==self.stage+1,"Out-of-order skill")
        self.tick=p.tick
        self.stage=stage
        model=self.actor[stage]
        pos,_,inverse=robot(p.q[-1])
        if first:
            check(p.observed==p.tick,"Need a fresh boundary image")
            self.hidden=None
            self.goal=tensor(p.goal)[None]
            self.ctx=model.context(tensor(pixel)[None],tensor(pos)[None],self.goal)
            self.prior=pos
        if p.observed==p.tick:
            desc,spatial=vision(self.net,np.stack([p.workspace,p.wrist])[None])
            self.view=model.encode_vision(tensor(desc),tensor(spatial))
        b,self.hidden=model.observe(tensor(p.q[-1])[None,None],tensor(p.previous)[None,None],
                    tensor(pos)[None,None],tensor(pos-self.prior)[None,None],
                    tensor(p.q[-1]-p.q[-2])[None,None],tensor([[p.tick-p.observed]]),
                    self.view[:,None],self.ctx[:,None],self.hidden)
        self.prior=pos
        chunk,evt=model.decode(b[:,0],self.goal,tensor(inverse)[None])
        return torch.cat((chunk.flatten(),evt.flatten(),b.flatten())).cpu().numpy()


def worker(fd,bundle):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    channel=Connection(fd)
    policy=ClosedLoop(bundle)
    for j in range(3):
        rgb=np.zeros((128,128,3),np.uint8)
        packet=ControlV2(np.zeros((5,9),np.float32),np.zeros(9,np.float32),rgb,rgb,j,j,j,
                         np.zeros(6 if not j else 3,np.float32))
        policy.step(packet,np.zeros(7,np.float32))
    forbidden=("training.rack_skills","training.revision_v2.demonstrator",
               "training.revision_v2.evaluate","training.revision_v2.visual_judge","isaaclab")
    check(not set(forbidden).intersection(sys.modules),"Teacher present at inference")

    def guard(evt,args):
        if evt in ("open","subprocess.Popen","os.system","socket.connect","os.listdir","os.scandir"):
            raise PermissionError("Policy is read-isolated")
        if evt=="import" and args[0] in forbidden:
            raise PermissionError("Disallowed policy module")

    sys.addaudithook(guard)
    channel.send_bytes(digest_id)
    while True:
        try:
            packet=channel.recv_bytes(LENGTH)
        except EOFError:
            return
        if not packet:
            return
        c,pixel=unpack(packet)
        prediction=policy.step(c,pixel)
        channel.send_bytes(prediction.tobytes())


if __name__=="__main__":
    import os
    path=Path(sys.argv[2])
    digest_id=digest(path/"bundle.json").encode()
    worker(int(sys.argv[1]),path)
    os._exit(0)
