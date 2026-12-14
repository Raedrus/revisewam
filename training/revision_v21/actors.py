"""PLACE reuses the learned kinematic arm decoder. Only the jaw family and bit vary."""
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.actors import SkillActor
from training.revision_v2.contracts import check, HORIZON

LEARNED=("P1","P2","P3","P4")
ANCHORS=(.002,.0107,.040)


def mode_targets(jaws):
    """Soft ramp labels for a three-mode actor. PLACE itself has only the two endpoints."""
    lo,mid,hi=ANCHORS
    a=((mid-jaws)/(mid-lo)).clamp(0,1)
    b=((jaws-mid)/(hi-mid)).clamp(0,1)
    return torch.stack((a,1-a-b,b),-1)


def decode_jaw(logits):
    # Equal logits prefer closed. LIGHT is not a supported PLACE command.
    return torch.where(logits[...,2]>logits[...,0],ANCHORS[2],ANCHORS[0])


class PlaceActor21(SkillActor):
    def __init__(self,arm):
        check(arm in LEARNED,"Unknown learned arm")
        super().__init__(2)
        self.arm=arm
        self.categorical=arm!="P1"
        self.bit=arm=="P4"
        self.obs[0]=nn.Linear(71,96)
        if self.categorical:
            self.motor=nn.Linear(128,HORIZON*10)
        self.cnn.requires_grad_(False)
        self.visual.requires_grad_(False)

    @torch.no_grad()
    def initialize(self,base):
        check(base.skill==2,"Wrong actor")
        old=base.state_dict()
        for name,target in self.state_dict().items():
            src=old[name]
            if name=="obs.0.weight":
                target[:,:70].copy_(src)
                target[:,70].zero_()
            elif self.categorical and name in ("motor.weight","motor.bias"):
                before=src.unflatten(0,(8,8))
                after=target.unflatten(0,(8,10))
                after[:,:7].copy_(before[:,:7])
                # Parent release threshold .0225 per finger. Map its logit margin to
                # two symmetric scores, leaving all seven arm channels unchanged.
                margin=before[:,7]-(.5625 if name=="motor.bias" else 0)
                after[:,7].copy_(-3.*margin)
                after[:,8].zero_()
                after[:,9].copy_(3.*margin)
            else:
                target.copy_(src)
        return self

    def observe(self,q,prev,xyz,velocity,dq,age,vision,context,opened,hidden=None):
        context=context.expand(-1,q.shape[1],-1)
        pose=(xyz-self.pose_mean)/self.pose_scale
        vel=velocity/self.vel_scale
        bit=opened if self.bit else torch.zeros_like(opened)
        f=torch.cat((q/self.arm_scale,(prev-q)/.05,dq/.01,pose,vel,
                     (xyz-context[...,:6])/self.pose_scale,age[...,None]/3,vision*.15,bit[...,None]),-1)
        r,h=self.memory(self.obs(f),hidden)
        b=torch.cat((r,pose,vel,q[...,7:]/.04,prev[...,7:]/.04,
                     (context[...,:6]-self.pose_mean)/self.pose_scale,
                     (context[...,6:]-self.pose_mean[:2])/self.pose_scale[:2]),-1)
        return b,h

    def decode(self,b,goal,pinv):
        pose=b[...,40:46]*self.pose_scale+self.pose_mean
        x=b[...,-2:-1]*self.pose_scale[:1]+self.pose_mean[:1]
        g=torch.cat((x,goal[...,1:2],torch.zeros_like(pose[...,2:5]),goal[...,2:3]),-1)
        error=(pose-g)/self.pose_scale
        code=torch.cat((error,torch.asinh(error*12)*.5),-1)
        h=self.trunk(torch.cat((b,code),-1))
        raw=self.motor(h).unflatten(-1,(HORIZON,10 if self.categorical else 8))
        arm=(raw[...,:6]*self.action_scale[:6])@pinv.transpose(-1,-2)
        arm=arm+F.pad(raw[...,6:7]*self.action_scale[6],(6,0))
        if self.categorical:
            logits=torch.stack((raw[...,7],torch.full_like(raw[...,8],-1e4),raw[...,9]),-1)
            jaw=decode_jaw(logits)
        else:
            logits=None
            jaw=.002+.038*torch.sigmoid(6.*(raw[...,7]-.5625))
        return torch.cat((arm,jaw[...,None]),-1),self.event(h).unflatten(-1,(HORIZON,3)),logits

    def forward(self,x):
        visual=self.encode_vision(x["desc"],x["spatial"])[x["idx"]]
        ctx=self.context(x["pixel"],x["xyz"][:,0],x["goal"])
        b,_=self.observe(x["q"],x["prev"],x["xyz"],x["velocity"],x["dq"],
                         x["age"],visual,ctx[:,None],x["opened"])
        return self.decode(b,x["goal"][:,None].expand(-1,b.shape[1],-1),x["pinv"])
