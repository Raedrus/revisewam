"""Goal-conditioned recurrent behavioral cloning. No skill scripts, clocks or grade inputs."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .contracts import HORIZON,check


def point_design(pixel):
    """Sensor-only nonlinear features of the two vertical limits of the colored region."""
    a=(pixel[...,2]-.37)*18
    b=(pixel[...,3]-.72)*6
    return torch.stack([torch.ones_like(a),a,b,a*b,a*a,b*b,a*a*b,a*b*b,a**3,b**3],-1)


class SkillActor(nn.Module):
    """Encoder memory resets at each learned handoff. Delta targets relative to measured arm."""
    def __init__(self,skill):
        super().__init__()
        self.skill=skill
        self.register_buffer("endpoint",torch.zeros(10,2))
        self.register_buffer("desc_mean",torch.zeros(768))
        self.register_buffer("desc_scale",torch.ones(768))
        self.register_buffer("action_scale",torch.tensor([.025,.025,.025,.110,.110,.110,.035,.04]))
        self.register_buffer("pose_scale",torch.tensor([.08,.09,.07,.10,.10,.69]))
        self.register_buffer("pose_mean",torch.tensor([.42,0.,.08,0.,0.,0.]))
        self.register_buffer("vel_scale",torch.tensor([.003,.003,.003,.008,.008,.022]))
        self.register_buffer("arm_scale",torch.tensor([1.,1.,1.,2.,1.,2.,2.,.04,.04]))
        self.cnn=nn.Sequential(nn.Conv2d(6,12,3,2,1),nn.SiLU(),nn.Conv2d(12,16,3,2,1),
                               nn.SiLU(),nn.Flatten(),nn.Linear(256,12),nn.Tanh())
        self.visual=nn.Sequential(nn.Linear(768,24),nn.SiLU(),nn.Linear(24,12),nn.Tanh())
        # Inputs contain no tick or stage-progress label.
        self.obs=nn.Sequential(nn.Linear(9+9+9+6+6+6+1+24,96),nn.SiLU(),nn.Linear(96,56))
        self.memory=nn.GRU(56,40,batch_first=True)
        # b = learned history plus pose, observed changes, fingers and reference frame.
        self.trunk=nn.Sequential(nn.Linear(64+12,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU())
        self.motor=nn.Linear(128,HORIZON*8)
        self.event=nn.Linear(128,HORIZON*3)

    @torch.no_grad()
    def calibrate(self,episodes):
        # Only per-episode pixels from the initial lift and the subsequently measured endpoint.
        # Calibration targets are recorded sensor readings from expert training trajectories.
        if self.skill==1:
            pixels=torch.tensor(np.stack([e["pixel"] for e in episodes]),dtype=torch.double)
            y=torch.tensor(np.stack([e["xyz"][-1,:2]-e["goal"][:2] for e in episodes]),dtype=torch.double)
            X=point_design(pixels)
            self.endpoint.copy_(torch.linalg.solve(X.T@X+.003*torch.eye(X.shape[1]),X.T@y))
        v=torch.tensor(np.concatenate([e["desc"] for e in episodes]))
        self.desc_mean.copy_(v.mean(0))
        self.desc_scale.copy_(v.std(0,unbiased=False).clamp_min(.25))

    def encode_vision(self,desc,spatial):
        a=self.cnn(spatial.float()/255.-.5)
        b=self.visual(((desc-self.desc_mean)/self.desc_scale).clamp(-4,4))
        return torch.cat((a,b),-1)

    def context(self,pixel,entry,goal):
        # No goal information for GRASP until decoding.
        if self.skill==1:
            endpoint=goal[:,:2]+point_design(pixel)@self.endpoint
        else:
            endpoint=entry[:,:2]
        return torch.cat((entry,endpoint),-1)

    def observe(self,q,prev,xyz,velocity,dq,age,vision,context,hidden=None):
        # q, prev [B,T,9]. Finite differences use only earlier observations.
        context=context.expand(-1,q.shape[1],-1)
        pose=(xyz-self.pose_mean)/self.pose_scale
        vel=velocity/self.vel_scale
        f=torch.cat([q/self.arm_scale,(prev-q)/.05,dq/.01,pose,vel,
                     (xyz-context[...,:6])/self.pose_scale,age[...,None]/3,vision*.15],-1)
        r,h=self.memory(self.obs(f),hidden)
        summary=torch.cat([r,pose,vel,q[...,7:]/.04,prev[...,7:]/.04,
                           (context[...,:6]-self.pose_mean)/self.pose_scale,
                           (context[...,6:]-self.pose_mean[:2])/self.pose_scale[:2]],-1)
        return summary,h

    def decode(self,b,goal,pinv):
        # The wrist compensation in CARRY was fitted by ridge regression, never read from setup.
        pose=b[...,40:46]*self.pose_scale+self.pose_mean
        if self.skill==0:
            g=torch.cat([goal[...,:3],torch.zeros_like(goal[...,:2]),goal[...,3:4]],-1)
        else:
            xy=b[...,-2:]*self.pose_scale[:2]+self.pose_mean[:2]
            xy=xy if self.skill==1 else torch.cat((xy[...,0:1],goal[...,1:2]),-1)
            g=torch.cat([xy,torch.zeros_like(pose[...,2:5]),goal[...,2:3]],-1)
        error=(pose-g)/self.pose_scale
        code=torch.cat([error,torch.asinh(error*12)*.5],-1)
        h=self.trunk(torch.cat((b,code),-1))
        raw=self.motor(h).unflatten(-1,(HORIZON,8))
        # Generic kinematic output basis for seven arm deltas. The first six outputs predict
        # a local pose increment. The seventh models a residual along the redundant joint.
        scale=self.action_scale
        arm=(raw[...,:6]*scale[:6])@pinv.transpose(-1,-2)
        arm=arm+F.pad(raw[...,6:7]*scale[6],(6,0))
        return torch.cat((arm,raw[...,7:8]*scale[7]),-1),self.event(h).unflatten(-1,(HORIZON,3))

    def forward(self,x):
        vision=self.encode_vision(x["desc"],x["spatial"])[x["idx"]]
        ctx=self.context(x["pixel"],x["xyz"][:,0],x["goal"])
        b,_=self.observe(x["q"],x["prev"],x["xyz"],x["velocity"],x["dq"],
                         x["age"],vision,ctx[:,None])
        return self.decode(b,x["goal"][:,None].expand(-1,b.shape[1],-1),x["pinv"])

