"""Order-independent learned invocation. No router features or task script here.

One worker holds one active GRU state. START resets the attempt. SWITCH resets
only the invocation. CONTINUE must consume the next measured observation of
the selected invocation. A switch cannot restore an abandoned actor.
"""
from multiprocessing.connection import Connection
from pathlib import Path
import os
import sys
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ControlV2,check,TICKS,array,load,verify,digest
from training.revision_v2.policy import models,tensor,LENGTH,unpack
from training.revision_v2.features import dino,vision,robot
from training.revision_v2.actuator import dispatch,event
from .actors import PlaceActor21
from .events import OpeningMemory

START,SWITCH,CONTINUE=range(3)
WIDTH=64+24+3*64+1


class Clock:
    """No script or successor lookup. Support is checked by the outer router."""
    def __init__(self):
        self.last=None
        self.seen=set()
        self.blocked=False

    def take(self,mode,p,pixel):
        check(type(p) is ControlV2 and type(mode) is int and mode in (START,SWITCH,CONTINUE),
              "Bad invocation request")
        array(pixel,(7,))
        if mode==START:
            self.seen=set()
            self.blocked=False
        else:
            last=self.last
            check(last is not None and not self.blocked and p.tick==last.tick+1 and
                  np.array_equal(p.q[:-1],last.q[1:]) and np.array_equal(p.previous,self.applied),
                  "Missing observation or unacknowledged action")
        if mode==CONTINUE:
            check(not self.finished and p.stage==self.last.stage and np.array_equal(p.goal,self.last.goal)
                  and np.array_equal(pixel,self.pixel),"Cannot change invocation context")
            if p.observed!=p.tick:
                check(p.observed==self.last.observed and np.array_equal(p.wrist,self.last.wrist)
                      and np.array_equal(p.workspace,self.last.workspace),"Noncausal frame reuse")
        else:
            check(p.observed==p.tick and p.stage not in self.seen,"Stale entry or repeated skill")
            self.seen.add(p.stage)
            self.pixel=pixel.copy()
            self.n=self.severe=0
        check(self.n<TICKS[p.stage],"Invocation exhausted")
        self.last=p
        self.n+=1

    def proposed(self,raw):
        p=self.last
        q=p.q[-1]
        self.applied=dispatch(q,raw[:8])
        bad=np.abs(q[:7]+raw[:7]-self.applied[:7]).max()>.010 or abs(float(raw[7]-self.applied[7]))>.005
        self.severe=self.severe+1 if bad else 0
        code=event(raw[64:67])
        self.finished=code==1
        self.blocked=code==2 or self.severe>=5


class Invocation:
    def __init__(self,base,weights):
        parent=models(base)
        self.net=dino()
        manifest=load(weights/"bundle.json")
        verify(weights,manifest)
        check(len(manifest)==3 and all(k.startswith("P1-") for k in manifest),"Wrong motor bundle")
        chosen=[]
        for item in sorted(manifest):
            model=PlaceActor21("P1")
            model.load_state_dict(torch.load(weights/item,map_location="cpu",weights_only=True),strict=True)
            chosen.append(model.eval().requires_grad_(False).cuda())
        self.actors=[[parent[0]],[parent[1]],chosen]
        self.clock=Clock()

    @torch.inference_mode()
    def run(self,p,pixel,mode):
        self.clock.take(mode,p,pixel)
        actors=self.actors[p.stage]
        pos,_,inv=robot(p.q[-1])
        if mode!=CONTINUE:
            self.goal=tensor(p.goal)[None]
            self.context=actors[0].context(tensor(pixel)[None],tensor(pos)[None],self.goal)
            self.h=[None]*len(actors)
            self.initial=pos
            self.opening=OpeningMemory()
        elif p.stage==2:
            self.opening.step(*(np.sum(q[7:],dtype=np.float64) for q in (p.q[-2],p.previous,p.q[-1])))
        if p.observed==p.tick:
            desc,spatial=vision(self.net,np.stack([p.workspace,p.wrist])[None])
            self.view=actors[0].encode_vision(tensor(desc),tensor(spatial))
        features=(tensor(p.q[-1])[None,None],tensor(p.previous)[None,None],
                  tensor(pos)[None,None],tensor(pos-self.initial)[None,None],
                  tensor(p.q[-1]-p.q[-2])[None,None],tensor([[p.tick-p.observed]]),
                  self.view[:,None],self.context[:,None])
        self.initial=pos
        if p.stage==2:
            features+= (tensor([[float(self.opening.opened_once)]]),)
        commands,logits,states=[],[],[]
        inv=tensor(inv)[None]
        for i,m in enumerate(actors):
            b,self.h[i]=m.observe(*features,self.h[i])
            u,e,*_=m.decode(b[:,0],self.goal,inv)
            commands.append(u)
            logits.append(e)
            states.append(b.flatten())
        def combine(xs):
            return (xs[0] if len(xs)==1 else torch.stack(xs).mean(0)).flatten()
        packet=torch.cat([combine(commands),combine(logits),*states])
        raw=np.zeros(WIDTH,np.float32)
        raw[:len(packet)]=packet.cpu().numpy()
        raw[-1]=self.opening.opened_once
        self.clock.proposed(raw)
        return raw


def worker(fd,base,weights):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.set_float32_matmul_precision("highest")
    pipe=Connection(fd)
    model=Invocation(base,weights)
    for j in (2,1,0):
        v=np.zeros((128,128,3),np.uint8)
        p=ControlV2(np.zeros((5,9),np.float32),np.zeros(9,np.float32),v,v,4,4,j,
                    np.zeros(3 if j else 6,np.float32))
        model.run(p,np.zeros(7,np.float32),START)
    forbidden=("training.rack_skills","training.revision_v2.demonstrator","training.revision_v2.evaluate",
               "training.revision_v2.visual_judge","training.revision_v21.corrections","isaaclab","sim.scene")
    check(not set(forbidden).intersection(sys.modules),"External dependence")
    fingerprint=(digest(base/"bundle.json")+digest(weights/"bundle.json")+digest(Path(__file__))).encode()
    def deny(evt,args):
        if evt in ("open","subprocess.Popen","os.system","socket.connect","os.listdir","os.scandir"):
            raise PermissionError("No invocation worker access")
        if evt=="import" and args[0] in forbidden:
            raise PermissionError("External policy code")
    sys.addaudithook(deny)
    pipe.send_bytes(fingerprint)
    while True:
        blob=pipe.recv_bytes(LENGTH+1)
        if not blob:
            return
        check(len(blob)==LENGTH+1,"Malformed invocation")
        p,pixel=unpack(blob[1:])
        pipe.send_bytes(model.run(p,pixel,blob[0]).tobytes())


if __name__=="__main__":
    worker(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
    os._exit(0)
