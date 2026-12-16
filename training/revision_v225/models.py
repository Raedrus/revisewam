"""Release-only developmental WAM. The seating factor has no target and is never returned."""
from dataclasses import fields
import torch
from torch import nn
from torch.nn import functional as F
from training.world_model.models_v21 import Place21
from training.revision_v2.contracts import DEST,check
from training.revision_v21.pools import PickupPrefix
from training.revision_v22.forecast import RestrictedPrior,SceneResidual
from training.revision_v22.belief import TaskBelief
from training.revision_v22.planning import OptionModel
from training.revision_v22.revision import tilt
from .sensors import summary


def seal(net):
    return net.eval().requires_grad_(False)


def state(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def frozen(cls,params,*args,device='cpu'):
    net=cls(*args)
    net.load_state_dict(params,strict=True)
    return seal(net.to(device))


class Response(nn.Module):
    """Independent hand and fixture paths meet only inside the conditional P1 transition."""
    def __init__(self,kind='both'):
        super().__init__()
        check(kind in ('both','hand','fixture'),'Unknown ablation')
        self.kind=kind
        self.core=Place21()
        self.effect=nn.Sequential(nn.Linear(68,96),nn.SiLU(),nn.Linear(96,64))
        self.modulate=nn.Linear(4,32)
        self.register_buffer('background',torch.zeros((3,128,192)))
        self.register_buffer('reference',torch.zeros((16,24,384)))
        self.register_buffer('mean_patch',torch.zeros((16,384)))
        self.register_buffer('estimated',torch.zeros(2,dtype=torch.bool))
        self.register_buffer('fallback',torch.zeros(2))

    @torch.no_grad()
    def initialize(self,hand,fixture,y):
        self.background.copy_(fixture[0].mean(0))
        self.reference.copy_(fixture[1].mean(0))
        self.mean_patch.copy_(hand[2].mean(0))
        n=y.isfinite().sum(0)
        pos=(y==1).sum(0)
        self.estimated.copy_((pos>0)&(n>pos))
        self.fallback.copy_(torch.log((pos+.5)/(n-pos+.5)))

    def read(self,hand):
        image,finger,patch=hand
        h=self.core.reader(image,finger,patch-self.mean_patch)
        return h*0 if self.kind=='fixture' else h

    def fixture(self,local,context):
        v=self.core.fixture((local-self.background)*4.,context-self.reference)
        return tuple(x*0 for x in v) if self.kind=='hand' else v

    def query(self,c,v):
        slots,g=v
        effect=self.effect(torch.cat([c,g,self.modulate(c)*g],1))
        # The untrained seat coordinate is completely excluded, including from gradients.
        logits=self.core.score(c,(slots,g),effect)[:,:2]
        logits=torch.where(self.estimated,logits,self.fallback)
        return logits,effect

    def forward(self,hand,fixture):
        c=self.read(hand)
        v=self.fixture(*fixture)
        z,t=self.query(c,v)
        return z,t,c

    def responses(self,c,v):
        n=len(c)
        z,t=self.query(c,tuple(x.expand(n,*x.shape[1:]) for x in v))
        return z.sigmoid().prod(1),t


def prefix(menu,seed,mode='main'):
    """A side of the contract. No V, task belief, placement response or reviewer."""
    check(set(menu)=={'key','intent','predictions','input'},'Unexpected prefix field')
    effect=summary(menu['predictions'][seed],mode)
    intent=menu['intent']
    n=len(intent)
    check(intent.shape==(7,6) and menu['key'].shape==(12288,),'Grasp menu only')
    # Predicted lift response and through-station forecast are both computed from reset.
    end=effect.new_zeros((n,64))
    end[:,:2]=effect[:,6:8]
    end[:,2:]=torch.cat([effect[:,:6],effect[:,8:]],1)
    return PickupPrefix(menu['key'][None].expand(n,-1).clone(),intent.clone(),
             effect.new_tensor(DEST).expand(n,-1).clone(),effect[:,:4].clone(),effect,end)


def gather(xs):
    return PickupPrefix(*(torch.cat([getattr(x,f.name) for x in xs]) for f in fields(PickupPrefix)))


class GraspForecast(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.prior=RestrictedPrior(torch.ones(1,k,dtype=torch.bool))
        self.delta=SceneResidual((k,))
        self.carry=nn.Sequential(nn.Linear(68,64),nn.SiLU(),nn.Linear(64,k))
        self.register_buffer('centres',torch.zeros(k,4))
        self.register_buffer('scale',torch.ones(4))
        self.register_buffer('survival',torch.zeros(7))

    def forward(self,obs):
        p=self.prior(obs)[:,0].detach()
        return self.delta(obs,p)

    def assign(self,c):
        return torch.cdist(c/self.scale,self.centres/self.scale).argmin(1)


class Router(nn.Module):
    """Shared recurrent belief, proposal, entry support, direct value and predicted successors."""
    def __init__(self):
        super().__init__()
        self.belief=TaskBelief()
        self.option=OptionModel()
        self.entry=nn.Linear(64,4)
        self.probe=nn.Linear(64,5)
        self.register_buffer('floor',torch.zeros(3))

    def encode(self,visible,hand,sense,h=None):
        z=self.belief(visible,hand,sense,h)
        z['choice']=self.entry(z['state'])
        return z

    def imagine(self,z,descriptors,fx):
        return self.option(z,descriptors,fx)


class Direct(nn.Module):
    """Rival on reset RGB and public action, trained on separate route outcomes."""
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(1536))
        self.register_buffer('scale',torch.ones(1536))
        self.visual=nn.Sequential(nn.Linear(1536,64),nn.LayerNorm(64),nn.SiLU())
        self.action=nn.Sequential(nn.Linear(2,64),nn.SiLU(),nn.Linear(64,64))
        self.head=nn.Sequential(nn.Linear(192,96),nn.SiLU(),nn.Linear(96,1))

    @torch.no_grad()
    def initialize(self,v):
        x=v.flatten(1)
        self.mu.copy_(x.mean(0))
        self.scale.copy_(x.std(0,unbiased=False).clamp_min(.05))

    def forward(self,v,goals):
        latent=self.visual((v.flatten(1)-self.mu)/self.scale)
        a=self.action(goals)
        x=latent[:,None].expand_as(a)
        return self.head(torch.cat([x,a,x*a],2)).squeeze(2)


def marginal(transport,distribution,values):
    check(distribution.shape[0]==len(transport) and distribution.shape[1:]==values.shape
          and torch.allclose(distribution.sum(1),torch.ones_like(transport),atol=1.e-6,rtol=0)
          and all(torch.isfinite(x).all() and (x>=0).all() and (x<=1).all()
                  for x in (distribution,values,transport)),'Invalid release expectation')
    return transport*(distribution@values)


def revised(distribution,residual):
    # Common offsets cancel. A zero correction recovers the frozen forecast.
    return tilt(distribution,residual)
