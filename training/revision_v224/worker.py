"""Read-isolated prediction service. A bounded, stateless input has no slot, time-to-go or grade."""
from dataclasses import replace
from multiprocessing.connection import Connection
import os
import sys
import numpy as np
import cv2
import torch
from training.revision_v2 import features,policy
from training.revision_v2.contracts import ControlV2,DEST
from training.revision_v2.actors import SkillActor
from training.revision_v21 import rollout
from training.revision_v21.relabel import fingerprint
from training.world_model.models_v2 import PandaFK
from training.revision_v222.responses import Response
from training.revision_v223.visual import Refresh,Visual
from .common import *
from .model import forecast


def encode(packet,pixel,goals):
    j=packet.stage
    check(type(packet) is ControlV2 and j in (0,1) and packet.observed==packet.tick and
          (packet.tick==0)==(j==0),'Only an invocation start')
    check(type(goals) is np.ndarray and goals.dtype==np.float32 and
          goals.shape==((7,6) if not j else (1,3)) and np.isfinite(goals).all(),'Public menu only')
    if not j:
        check(any(np.array_equal(packet.goal,x) for x in goals),'Different intent')
        base=goals[1]
        axis=np.array([np.cos(base[3]),np.sin(base[3])])
        for u,x in zip(PANEL,goals):
            check(np.allclose(x[:2],base[:2]+u.x*.001*axis,atol=1e-7,rtol=0) and
                  x[2]==np.float32(u.z*.001) and x[3]==base[3] and
                  np.array_equal(x[-2:],u.normalized()),'Mismatched alternatives')
        # Never reveal which of the seven actions the experimenter assigned.
        packet=replace(packet,goal=base)
    else:check(np.array_equal(packet.goal,goals[0]) and np.array_equal(packet.goal,np.array(DEST,np.float32)),
               'Private destination')
    return policy.pack(packet,pixel)+goals.tobytes()


def decode(raw):
    p,px=policy.unpack(raw[:policy.LENGTH])
    goals=np.frombuffer(raw[policy.LENGTH:],dtype='<f4').copy().reshape((-1,3 if p.stage else 6))
    check(raw==encode(p,px,goals),'Unrecognized forecast request')
    return p,px,goals


def entry(actor,p,px,goals,v):
    n=len(goals)
    def repeat(t):return torch.tensor(t,dtype=torch.float32)[None].expand(n,*np.shape(t)).contiguous()
    q=repeat(p.q)
    prev=repeat(p.previous)
    goal=torch.tensor(goals)
    xyz=repeat(features.robot(p.q[-1])[0])
    ctx=actor.context(repeat(px),xyz,goal)
    frame=v.expand(n,-1).contiguous()
    features_in=[q[:,-1],prev,xyz,torch.zeros_like(xyz),q[:,-1]-q[:,-2],torch.zeros(n),frame,ctx]
    check(torch.equal(ctx,ctx[:1].expand_as(ctx)),'GRASP context depends on assignment')
    # An observation arrives once, before the action comparison. Share that exact update.
    b=actor.observe(*(x[:1,None] for x in features_in))[0].expand(n,1,64).contiguous()
    zero=torch.zeros(n,dtype=torch.long)
    check(b.shape==(n,1,64) and (p.stage or torch.equal(b,b[:1].expand_as(b))),'Goal leaked into GRASP entry')
    return rollout.State21(p.stage,b,q,prev,zero,zero+p.tick%3,frame,ctx,goal,torch.zeros(n,4,dtype=torch.bool),
                          zero,torch.ones(n,dtype=torch.bool),zero.bool(),torch.zeros(n,64))


class Service:
    def __init__(self):
        table=frozen()['weights']
        self.identity=digest(LOCK)
        self.fk=PandaFK()
        self.actors=[]
        self.fits={}
        for j in range(2):
            actor=SkillActor(j)
            for seed in SEEDS:
                key=f'{j}-{seed}'
                pack=torch.load(WEIGHTS/(key+'.pt'),map_location='cpu',weights_only=True)
                if seed==SEEDS[0]:actor.load_state_dict(pack['actor'])
                fast=Refresh(Response(j).eval().requires_grad_(False),Visual(j,'plain'))
                fast.load_state_dict(pack['fast'])
                check((pack['skill'],pack['seed'])==(j,seed) and fingerprint(actor)==table[key]['actor']
                      and fingerprint(fast)==table[key]['fast'],'Stale forecast dependency')
                self.fits[j,seed]=(fast.eval().requires_grad_(False),pack['forecast'])
            self.actors.append(actor.eval().requires_grad_(False))
        self.net=features.dino()
        self.vision=[SkillActor(j).cuda().eval().requires_grad_(False) for j in range(2)]
        for m,a in zip(self.vision,self.actors):m.load_state_dict(a.state_dict())

    @torch.no_grad()
    def read(self,raw):
        p,px,goals=decode(raw)
        j=p.stage
        values=features.vision(self.net,np.stack((p.workspace,p.wrist))[None])
        v=self.vision[j].encode_vision(*(torch.from_numpy(x).cuda() for x in values)).cpu()
        s=entry(self.actors[j],p,px,goals,v)
        forecasts={}
        for seed in SEEDS:
            motion,case=self.fits[j,seed]
            forecasts[str(seed)]=forecast(s,self.actors[j],self.fk,motion,case)
        return dict(observation=digest(raw),model=self.identity,goal=goals.tolist(),stage=j,entry=s.actor[0,0].tolist(),
                    seeds=forecasts)


def serve(fd):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cv2.setNumThreads(1)
    channel=Connection(fd)
    system=Service()
    rgb=np.zeros((128,128,3),np.uint8)
    for j in (0,1):
        goals=np.array([DEST] if j else [[.46+.001*a.x,-.1,a.z*.001,0.,*a.normalized()] for a in PANEL],np.float32)
        q=np.tile(np.array([.1,.2,.3,-1.7,.1,1.8,.5,.016,.016],np.float32),(5,1))
        p=ControlV2(q,q[-1],rgb,rgb,j,j,j,goals[0])
        serial(system.read(encode(p,np.zeros(7,np.float32),goals)))
    forbidden=('isaaclab','training.revision_v2.evaluate','training.revision_v224.targets',
               'training.revision_v224.collect','training.revision_v224.fit','training.rack_skills')
    check(not set(forbidden).intersection(sys.modules),'Audit dependency in inference')
    def guard(evt,args):
        if evt in ('open','subprocess.Popen','os.system','socket.connect','os.listdir','os.scandir'):
            raise PermissionError('Frozen predictor')
        if evt=='import' and args[0] in forbidden:raise PermissionError('Hidden source')
    sys.addaudithook(guard)
    channel.send_bytes(system.identity.encode())
    while True:
        try:raw=channel.recv_bytes(policy.LENGTH+7*6*4)
        except EOFError:return
        if not raw:return
        channel.send_bytes(serial(system.read(raw)))


if __name__=='__main__':
    serve(int(sys.argv[1]))
    os._exit(0)
