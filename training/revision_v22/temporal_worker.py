"""Isolated temporal P1 worker. Same protocol and unmodified actuator acknowledgement."""
from multiprocessing.connection import Connection
from pathlib import Path
import os
import sys
import cv2
import numpy as np
import torch
from training.revision_v2.contracts import ControlV2,DEST,array,check,load,verify,digest
from training.revision_v2.features import robot,dino,vision
from training.revision_v2.policy import tensor,LENGTH,unpack
from training.revision_v21.invocation import START,CONTINUE,WIDTH,Clock,OpeningMemory
from .release_actor import ReleaseActor,predicted_frame
from .temporal_policy import MotionContext


def parse(blob):
    check(len(blob)>0 and blob[0] in (START,CONTINUE),'Unknown PLACE mode')
    start=blob[0]==START
    check(len(blob)==LENGTH+1+48*start,'Additional or absent sensor data')
    p,pixel=unpack(blob[1:1+LENGTH])
    check(p.stage==2 and np.array_equal(p.goal,np.asarray(DEST,np.float32)),'Wrong invocation')
    z=array(np.frombuffer(blob[-48:],'<f8').copy(),(6,),np.float64) if start else None
    return p,pixel,blob[0],z


class Ensemble:
    def __init__(self,weights):
        manifest=load(weights/'bundle.json')
        verify(weights,manifest)
        check(set(manifest)=={'P1-'+str(i)+'/place.pt' for i in (21341,21342,21343)},'Incomplete ensemble')
        self.context_model=load(weights/'context.json')
        self.models=[]
        for k in sorted(manifest):
            model=ReleaseActor()
            model.load_state_dict(torch.load(weights/k,weights_only=True,map_location='cpu'))
            self.models.append(model.cuda().eval().requires_grad_(False))
        self.motion=MotionContext(Path('motion'))
        self.net=dino()
        self.clock=Clock()

    @torch.inference_mode()
    def run(self,p,pixel,mode,z):
        self.clock.take(mode,p,pixel)
        pos,_,inv=robot(p.q[-1])
        if mode==START:
            self.goal=tensor(p.goal)[None]
            self.context=self.models[0].context(tensor(pixel)[None],tensor(pos)[None],self.goal)
            self.frame=(tensor(predicted_frame(self.context_model,z,p.goal))[None]
                        if self.context_model is not None else None)
            self.h=[None]*3
            self.last=pos
            self.opening=OpeningMemory()
        else:
            self.opening.step(*(np.sum(x[7:],dtype=np.float64) for x in (p.q[-2],p.previous,p.q[-1])))
        if p.observed==p.tick:
            desc,spatial=vision(self.net,np.stack([p.workspace,p.wrist])[None])
            self.view=self.models[0].encode_vision(tensor(desc),tensor(spatial))
        x=(tensor(p.q[-1])[None,None],tensor(p.previous)[None,None],
           tensor(pos)[None,None],tensor(pos-self.last)[None,None],
           tensor(p.q[-1]-p.q[-2])[None,None],tensor([[p.tick-p.observed]]),
           self.view[:,None],self.context[:,None],tensor([[0.]]))
        window=self.motion.observe(pos,self.last,z,p.goal)
        self.last=pos
        actions,events,recurrent,prior=[],[],[],[]
        inv=tensor(inv)[None]
        for i,m in enumerate(self.models):
            b,self.h[i]=m.observe(*x,self.h[i])
            u,e,base=m.head(b[:,0],self.goal,inv,self.frame)
            prior.append(base[0,0])
            actions.append(u)
            events.append(e)
            recurrent.append(b.flatten())
        jaws=self.motion.decoder(window,torch.stack(prior),x[0][0,0,7:].sum().view(1),
                                 x[1][0,0,7:].sum().view(1))
        # Assemble each complete bounded command before the ordinary member reduction.
        members=[]
        for i,a in enumerate(actions):
            first=torch.cat((a[0,0,:7],jaws[i:i+1]))[None]
            members.append(torch.cat((first,a[0,1:]),0))
        raw=torch.cat([torch.stack(members).mean(0).flatten(),torch.stack(events).mean(0).flatten(),
                       *recurrent,tensor([float(self.opening.opened_once)])]).cpu().numpy()
        array(raw,(WIDTH,))
        self.clock.proposed(raw)
        return raw


def run(fd):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cv2.setNumThreads(1)
    port=Connection(fd)
    weights=Path('weights')
    verify(Path('.'),load(Path('runtime.json')))
    actor=Ensemble(weights)
    image=np.zeros((128,128,3),np.uint8)
    p=ControlV2(np.zeros((5,9),np.float32),np.zeros(9,np.float32),image,image,
                4,4,2,np.array(DEST,np.float32))
    actor.run(p,np.zeros(7,np.float32),START,np.zeros(6,np.float64))
    forbidden=('training.revision_v22.clearance_teacher','training.revision_v22.release_data',
               'training.revision_v22.release_fit','training.revision_v22.reviewer','training.rack_skills',
               'training.revision_v22.temporal_margin','training.revision_v22.temporal_jaw',
               'training.revision_v22.settling_practice','training.revision_v22.jaw_risk',
               'training.revision_v2.evaluate','training.revision_v2.demonstrator','isaaclab','sim.scene')
    check(not set(forbidden).intersection(sys.modules),'Unexpected import')
    identity=digest(Path('runtime.json'))
    def deny(evt,args):
        if evt in ('open','subprocess.Popen','os.system','socket.connect','os.listdir','os.scandir'):
            raise PermissionError('No worker file or network access')
        if evt=='import' and args[0] in forbidden:raise PermissionError('No external action source')
    sys.addaudithook(deny)
    port.send_bytes(identity.encode())
    while True:
        raw=port.recv_bytes(LENGTH+49)
        if not raw:return
        port.send_bytes(actor.run(*parse(raw)).tobytes())


if __name__=='__main__':
    run(int(sys.argv[1]))
    os._exit(0)
