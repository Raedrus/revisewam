"""ReviseWAM 2.0.1. Deterministic learned skill effects, no simulation dependencies."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F

from training.revision_v2.actuator import imagine
from training.revision_v2.contracts import check
from training.revision_v2.sensors import PANDA_ORIGINS,PANDA_ROTATIONS,TIP_OFFSET,HAND_ROTATION
from .models import CoordConvStem,SimNorm

B=64
STATE=B+9+9+1
GOAL=(6,3,3)
H=3


def mlp(n,out,hidden=128):
    return nn.Sequential(nn.Linear(n,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,out))


def state(b,q,previous,age):
    check(b.shape[-1]==B and q.shape[-1]==previous.shape[-1]==9,"Invalid state")
    return torch.cat([b,q,previous,age.reshape(*q.shape[:-1],1).to(q)],-1)


class PandaFK(nn.Module):
    """Batched geometric Jacobian for the same learned decoder in live and imagined action."""
    def __init__(self):
        super().__init__()
        for name,x in (("origins",PANDA_ORIGINS),("rotations",PANDA_ROTATIONS),
                       ("tip",TIP_OFFSET),("hand",HAND_ROTATION)):
            self.register_buffer(name,torch.tensor(x,dtype=torch.float64))

    def forward(self,q):
        q64=q[...,:7].double()
        c,s=torch.cos(q64),torch.sin(q64)
        zero,one=torch.zeros_like(c),torch.ones_like(c)
        turn=torch.stack([c,-s,zero,s,c,zero,zero,zero,one],-1).unflatten(-1,(3,3))
        xyz=torch.zeros_like(q64[...,:3])
        rot=torch.eye(3,dtype=torch.float64,device=q.device).expand(*xyz.shape[:-1],3,3)
        axes,points=[],[]
        for i in range(7):
            xyz=xyz+rot@self.origins[i].double()
            rot=rot@self.rotations[i].double()
            axes.append(rot[...,2])
            points.append(xyz)
            rot=rot@turn[...,i,:,:]
        xyz=xyz+.107*rot[...,2]+(rot@self.hand.double())@self.tip.double()
        axes=torch.stack(axes,-2)
        jac=torch.cat([torch.linalg.cross(axes,xyz.unsqueeze(-2)-torch.stack(points,-2)),axes],-1).transpose(-1,-2)
        eye=torch.eye(6,device=q.device,dtype=torch.float64)
        inverse=torch.linalg.solve(jac@jac.transpose(-1,-2)+.0009*eye,jac).transpose(-1,-2)
        return xyz.to(q),inverse.to(q)


class ActionDynamics(nn.Module):
    """One application of a measured command. Goal input is the legal skill goal."""
    def __init__(self,j):
        super().__init__()
        self.net=mlp(STATE+9+GOAL[j],B+9+3+1+3)
        self.j=j
        self.register_buffer("center",torch.zeros(STATE+9+GOAL[j]))
        self.register_buffer("scale",torch.ones_like(self.center))
        self.register_buffer("target_mean",torch.zeros(B+9+4))
        self.register_buffer("target_scale",torch.cat([torch.ones(B),torch.full((9,),.01),torch.ones(4)]))
        self.register_buffer("command_use",torch.ones(1))

    def inputs(self,x,u,goal):
        return torch.cat([x,(u-x[...,B:B+9])*20*self.command_use,goal],-1)

    @torch.no_grad()
    def calibrate(self,x,u,goal,next_b,known,q1,tip,gap,*,blind=False):
        check(known.any() and len(x)==len(known),"No measured latent successors")
        self.command_use.fill_(0. if blind else 1.)
        f=self.inputs(x,u,goal)
        self.center.copy_(f.mean(0))
        self.scale.copy_(f.std(0,unbiased=False).clamp_min(.01))
        def stats(v,minimum):
            return v.mean(0),v.std(0,unbiased=False).clamp_min(minimum)
        parts=[stats(next_b[known]-x[known,:B],.01),stats(q1-x[:,B:B+9],.0004),
               stats(tip,.005),stats(gap[:,None],.001)]
        self.target_mean.copy_(torch.cat([p[0] for p in parts]))
        self.target_scale.copy_(torch.cat([p[1] for p in parts]))

    def forward(self,x,u,goal):
        check(x.shape[-1]==STATE and u.shape[-1]==9 and goal.shape[-1]==GOAL[self.j],"Step shape")
        b,q,prev,age=x.split((B,9,9,1),-1)
        # State contains the previously accepted target, not a teacher suggestion.
        z=self.net(((self.inputs(x,u,goal)-self.center)/self.scale).clamp(-12,12))
        v=z[...,:-3]*self.target_scale+self.target_mean
        db,dq,tip,gap=v.split([B,9,3,1],-1)
        event=z[...,-3:]
        xnext=state(b+db,q+dq,u,(age+1)%3)
        return dict(state=xnext,tip=tip,gap=gap.squeeze(-1),event=event)


class SkillRollout(nn.Module):
    """The actor decoder remains frozen. Its learned state comes from real or predicted observations."""
    def __init__(self,j,actor):
        super().__init__()
        self.actor=actor.eval().requires_grad_(False)
        self.step=ActionDynamics(j)
        self.fk=PandaFK()
        self.j=j
        self.register_buffer("use_prefix",torch.tensor(True))
        self.summary=mlp(STATE+GOAL[j]+H*(STATE+9+3+1),128)

    def train(self,mode=True):
        super().train(mode)
        self.actor.eval()
        return self

    def forward(self,x,goal,*,intervention=None):
        check(x.ndim==goal.ndim==2 and x.shape[-1]==STATE,"Flatten candidates first")
        prefix=[x,goal]
        active=torch.ones(len(x),device=x.device,dtype=torch.bool)
        aborted=torch.zeros_like(active)
        states,commands,actions,logits,masks=[],[],[],[],[]
        for t in range(H):
            b,q,prev,_=x.split([B,9,9,1],-1)
            _,pinv=self.fk(q)
            act,evt=self.actor.decode(b,goal,pinv)
            proposal=act[:,0]
            if intervention is not None:
                proposal=intervention(t,proposal)
            u=imagine(q,proposal)
            # Match the actuator tie priority. An abort prevents dispatch.
            event=2-evt[:,0].flip(-1).argmax(-1)
            aborted=aborted | (active & (event==2))
            valid=active & (event!=2)
            nxt=self.step(x,u,goal)["state"]
            x=torch.where(valid[:,None],nxt,x)
            done=(event!=0)
            code=F.one_hot(event,3).to(x)
            prefix.extend([x*valid[:,None],u*valid[:,None],code*active[:,None],valid[:,None].to(x)])
            states.append(x*valid[:,None])
            commands.append(u*valid[:,None])
            actions.append(proposal*active[:,None])
            logits.append(evt[:,0]*active[:,None])
            masks.append(valid)
            active=active & ~done
        design=torch.cat((prefix[0],prefix[1],torch.cat(prefix[2:],-1)*self.use_prefix),-1)
        return dict(features=self.summary(design),aborted=aborted & self.use_prefix,last=x,
                    states=torch.stack(states,1),applied=torch.stack(commands,1),
                    proposed=torch.stack(actions,1),events=torch.stack(logits,1),mask=torch.stack(masks,1))


class Moments(nn.Module):
    """Only fit rows set these units. Stored as part of the model, including on replay."""
    def __init__(self,n):
        super().__init__()
        self.register_buffer("mean",torch.zeros(n))
        self.register_buffer("scale",torch.ones(n))

    @torch.no_grad()
    def fit(self,value,floor):
        check(len(value)>0 and torch.isfinite(value).all(),"Invalid calibrated rows")
        self.mean.copy_(value.mean(0))
        self.scale.copy_(torch.maximum(value.std(0,unbiased=False),value.new_tensor(floor)))

    def normalize(self,x):
        return (x-self.mean)/self.scale

    def forward(self,z):
        return z*self.scale+self.mean


class EventSupport(nn.Module):
    """Head-wise fallback for single-class training sets, with distributions preserved."""
    def __init__(self,n):
        super().__init__()
        self.register_buffer("fallback",torch.zeros(n))
        self.register_buffer("fixed",torch.zeros(n,dtype=torch.bool))

    @torch.no_grad()
    def fit(self,y):
        check(y.shape[1:]==self.fallback.shape,"Event support")
        yes=(y==1).sum(0)
        no=(y==0).sum(0)
        self.fixed.copy_((yes==0)|(no==0))
        self.fallback.copy_(((yes+1)/(no+1)).log())

    def forward(self,logits):
        return torch.where(self.fixed,self.fallback,logits)


class BaseWorldModelV2(nn.Module):
    def __init__(self,grasp,carry):
        super().__init__()
        self.grasp=SkillRollout(0,grasp)
        self.carry=SkillRollout(1,carry)
        self.enter=mlp(128+3,STATE-1+2+4)
        self.arrive=mlp(128,B+1+4)
        self.start_z=nn.Linear(STATE,B)
        self.lift_z=nn.Linear(STATE,B)
        self.norm=SimNorm(B,8)
        self.observed_arrival=mlp(3*8*8+9+3,B)
        self.reconstruct=nn.Linear(B,4)
        self.enter_units=Moments(STATE-1)
        self.lift_units=Moments(4)
        self.arrival_units=Moments(4)
        self.survival_support=EventSupport(3)
        self.start_reconstruction=nn.Linear(B,B)
        self.lift_reconstruction=nn.Linear(B,4)

    def target(self,hand,q,tip):
        embedding=self.norm(self.observed_arrival(torch.cat([F.adaptive_avg_pool2d(hand,(8,8)).flatten(1),q,tip],-1)))
        return embedding,self.reconstruct(embedding)

    def forward(self,x0,a,g,*,grasp_change=None,carry_change=None):
        gr=self.grasp(x0,a,intervention=grasp_change)
        raw=self.enter(torch.cat([gr["features"],g],-1))
        entry,logits,endpoint=raw.split([STATE-1,2,4],-1)
        lift=torch.cat([self.enter_units(entry),torch.zeros_like(entry[:,:1])],-1)
        cr=self.carry(lift,g,intervention=carry_change)
        zA,la,arrival=self.arrive(cr["features"]).split([B,1,4],-1)
        return dict(xL=lift,z0=self.norm(self.start_z(x0)),zL=self.norm(self.lift_z(lift)),zA=self.norm(zA),
                    survival=self.survival_support(torch.cat([logits,la],-1)),
                    lift_endpoint=self.lift_units(endpoint),arrival_endpoint=self.arrival_units(arrival),
                    grasp=gr,carry=cr)


class HandBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial=CoordConvStem(3,48)
        self.finger=nn.Sequential(nn.Linear(20,24),nn.SiLU())
        self.weight=nn.Parameter(torch.zeros(16))
        self.project=nn.Linear(384,32)
        self.read=nn.Sequential(nn.Linear(104,128),nn.SiLU(),nn.Linear(128,4))

    def forward(self,hand,fingers,patch):
        check(fingers.shape[1:]==(4,5) and patch.shape[1:]==(16,384),"Measured hand evidence required")
        weighted=(patch*self.weight.softmax(0)[None,:,None]).sum(1)
        return self.read(torch.cat([self.spatial(hand),self.finger(fingers.flatten(1)),self.project(weighted)],-1))


class ExpandableGripReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=HandBlock()
        self.extra=None

    def widen(self):
        check(self.extra is None,"Single expansion only")
        self.core.eval().requires_grad_(False)
        self.extra=HandBlock().to(next(self.core.parameters()))
        return self

    def train(self,mode=True):
        super().train(mode)
        if self.extra is not None:
            self.core.eval()
        return self

    def forward(self,*hand):
        first=self.core(*hand)
        return first if self.extra is None else torch.cat([first,self.extra(*hand)],-1)


class FixtureEncoderV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=CoordConvStem(3,32)

    def forward(self,nest):
        return self.stem(nest)


def widen_input(layer):
    new=nn.Linear(layer.in_features+4,layer.out_features).to(layer.weight)
    with torch.no_grad():
        new.weight.zero_()
        new.weight[:,:-4].copy_(layer.weight)
        new.bias.copy_(layer.bias)
    return new


class FactoredScorer(nn.Module):
    """Placement dynamics operate on a predicted entry in both forecast and readout arms."""
    def __init__(self,actor):
        super().__init__()
        self.init=mlp(32+4,STATE-1)
        self.place=SkillRollout(2,actor)
        self.terminal=mlp(128,B)
        self.auxiliary=nn.Linear(B,5)
        self.wrist=nn.Linear(B,48)
        self.entry_units=Moments(STATE-1)
        self.endpoint_units=Moments(4)
        self.outcomes=EventSupport(2)
        self.head=mlp(32+B+4,2)
        self.d=4

    def widen(self):
        check(self.d==4,"Width")
        self.init[0]=widen_input(self.init[0])
        self.head[0]=widen_input(self.head[0])
        self.d=8
        return self

    def forward(self,c,v,g,*,place_change=None):
        check(c.shape[-1]==self.d,"Grip width")
        # Keep the new coordinates at the end of each expanding map.
        raw=self.init(torch.cat([v,c],-1))
        entry=torch.cat([self.entry_units(raw),torch.zeros_like(raw[:,:1])],-1)
        roll=self.place(entry,g,intervention=place_change)
        z=self.terminal(roll["features"])
        logits=self.head(torch.cat([v,z,c],-1))
        aux=self.auxiliary(z)
        endpoint=torch.cat((self.endpoint_units(aux[:,:4]),aux[:,4:]),-1)
        return dict(logits=self.outcomes(logits),entry=entry,z=z,place=roll,endpoint=endpoint,
                    exit_wrist=self.wrist(z))

    def auxiliary_path(self,c,v,g):
        return self(c.detach(),v.detach(),g)


class GripForecasterV2(nn.Module):
    """One four-coordinate branch. Correction is identically zero without support."""
    def __init__(self):
        super().__init__()
        self.f=nn.Linear(768,64)
        self.codes=Moments(4)
        self.visual_units=Moments(768)
        self.lift=mlp(B+B+64+2+3,4)
        self.carry=mlp(B+B+4+2+3,4)
        self.lift_context=mlp(B+2+7,4)
        self.carry_context=mlp(B+2+7,4)

    def freeze_prior(self):
        for m in (self.f,self.lift,self.carry):
            m.eval().requires_grad_(False)

    def forward(self,z0,zL,zA,views,a,g,etaL,etaC):
        pick=self.lift(torch.cat((z0,zL,self.f(self.visual_units.normalize(views)),a,g),-1))
        delta=self.carry(torch.cat((zL,zA,pick,a,g),-1))
        lift=pick+etaL[:,-1:]*self.lift_context(torch.cat((zL,a,etaL),-1))
        change=delta+etaC[:,-1:]*self.carry_context(torch.cat((zA,a,etaC),-1))
        actual=self.codes(lift)
        difference=change*self.codes.scale
        return dict(lift=actual,delta=difference,arrival=actual+difference,
                    prior_lift=self.codes(pick),prior_delta=delta*self.codes.scale)


class ForecastBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches=nn.ModuleList([GripForecasterV2()])

    def widen(self):
        check(len(self.branches)==1,"Width cap")
        self.branches[0].eval().requires_grad_(False)
        self.branches.append(GripForecasterV2().to(next(self.parameters())))
        return self

    def forward(self,z0,zL,zA,views,a,g,eta):
        check(len(eta)==len(self.branches),"Memory width")
        outputs=[m(z0,zL,zA,views,a,g,*e) for m,e in zip(self.branches,eta,strict=True)]
        return {k:torch.cat([o[k] for o in outputs],-1) for k in outputs[0]}

