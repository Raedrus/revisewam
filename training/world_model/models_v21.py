"""ReviseWAM 2.1. Relational placement and frozen-base response expansion.

All tensors are batched. This module has no access to an archive, actor
registry, fixture label, terminal state, setup mode or scoring process.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import check
from .models_v2 import HandBlock,FixtureEncoderV2


def xy(height,width):
    # Pixel centres after resizing the calibrated plane. Values in units of
    # 80 mm in both axes, retaining metric aspect under non-square sampling.
    y=(torch.arange(height)+.5)*(256/height)-.5
    x=(torch.arange(width)+.5)*(384/width)-.5
    return torch.stack(torch.meshgrid(y*(1.3/255)-.65,x*(2/383)-1,indexing="ij")[::-1],0)[None]


class FixtureEncoderV21(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("plane",xy(128,192))
        self.register_buffer("context_xy",xy(16,24))
        self.register_buffer("local_xy",xy(32,48))
        self.local=nn.Sequential(nn.Conv2d(5,32,3,2,1),nn.SiLU(),nn.Conv2d(32,64,3,2,1),nn.SiLU())
        self.project=nn.Sequential(nn.Linear(384,64),nn.LayerNorm(64))
        self.fuse=nn.Sequential(nn.Linear(130,64),nn.SiLU(),nn.LayerNorm(64))
        self.fine=nn.Sequential(nn.Linear(66,64),nn.LayerNorm(64))
        self.queries=nn.Parameter(torch.randn(4,64)*.1)
        self.anchors=nn.Parameter(torch.randn(4,2)*.2)
        self.coord=nn.Linear(2,64)
        self.coarse=nn.MultiheadAttention(64,4,batch_first=True)
        self.refine=nn.MultiheadAttention(64,4,batch_first=True)
        self.pool=nn.Linear(64,32)
        self.slot=nn.Sequential(nn.LayerNorm(64),nn.Linear(64,32))

    def forward(self,local,context):
        n=local.shape[0]
        check(local.shape==(n,3,128,192) and context.shape==(n,16,24,384),"Invalid fixture views")
        def grid(x):
            return x.expand(n,-1,-1,-1).permute(0,2,3,1)
        image=self.local(torch.cat([local,self.plane.expand(n,-1,-1,-1)],1))
        reduced=F.avg_pool2d(image,2).permute(0,2,3,1)
        coarse=self.fuse(torch.cat([reduced,self.project(context.detach()),grid(self.context_xy)],-1)).flatten(1,2)
        detail=self.fine(torch.cat([image.permute(0,2,3,1),grid(self.local_xy)],-1)).flatten(1,2)
        query=(self.queries+self.coord(self.anchors.tanh()))[None].expand(n,-1,-1)
        c=self.coarse(query,coarse,coarse,need_weights=False)[0]
        s=self.refine(query+c,detail,detail,need_weights=False)[0]
        return self.slot(c+s),self.pool(coarse.mean(1))


class Reader21(HandBlock):
    def __init__(self):
        super().__init__()
        self.norm=nn.ModuleList([nn.LayerNorm(k) for k in (48,24,32)])

    def branches(self,hand,fingers,patch):
        check(fingers.shape[1:]==(4,5) and patch.shape[1:]==(16,384),"Missing hand measurements")
        z=self.spatial(hand),self.finger(fingers.flatten(1)),self.project(
            (patch.detach()*self.weight.softmax(0)[None,:,None]).sum(1))
        return tuple(norm(branch) for norm,branch in zip(self.norm,z,strict=True))

    def forward(self,*sensors):
        return self.read(torch.cat(self.branches(*sensors),-1))


class RelationalScorerV21(nn.Module):
    """The input f_place is the predicted summary under the frozen policy."""
    def __init__(self,interaction="slots"):
        super().__init__()
        check(interaction in ("concat","bilinear","slots"),"Unsupported scorer")
        self.interaction=interaction
        self.q=nn.Linear(4,32)
        self.cross=nn.MultiheadAttention(32,4,batch_first=True)
        self.hold=nn.Linear(4,32)
        self.fixture=nn.Linear(32,32)
        self.norm=nn.ModuleList(nn.LayerNorm(k) for k in (4,32,32,32,64))
        # Equal nominal capacity across controls. Unused blocks are exactly zero.
        self.output=nn.Sequential(nn.Linear(164,128),nn.SiLU(),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,3))

    def forward(self,c,v,f_place):
        slots,g=v
        n=len(c)
        check(c.shape==(n,4) and g.shape==(n,32) and f_place.shape==(n,64),"Bad placement features")
        zero=torch.zeros_like(g)
        if self.interaction=="slots":
            check(slots is not None and slots.shape==(n,4,32),"Missing fixture slots")
            u=self.cross(self.q(c)[:,None],slots,slots,need_weights=False)[0].squeeze(1)
        else:
            u=zero
        product=self.hold(c)*self.fixture(g)/math.sqrt(32) if self.interaction!="concat" else zero
        z=[norm(x) if x is not zero else zero for norm,x in zip(self.norm,(c,g,u,product,f_place),strict=True)]
        return self.output(torch.cat(z,dim=1))


class Place21(nn.Module):
    def __init__(self,rectangular=True,interaction="slots"):
        super().__init__()
        check(rectangular or interaction!="slots","Square control has no slots")
        self.reader=Reader21()
        self.rectangular=rectangular
        self.fixture=FixtureEncoderV21() if rectangular else FixtureEncoderV2()
        self.score=RelationalScorerV21(interaction)

    def encode_fixture(self,*images):
        return self.fixture(*images) if self.rectangular else (None,self.fixture(*images))

    def forward(self,hand,images,f_place):
        return self.score(self.reader(*hand),self.encode_fixture(*images),f_place)


class ResponseExtension21(nn.Module):
    """A single permitted 4 -> 8 expansion. Old logits remain exactly recoverable."""
    def __init__(self,base,control=False):
        super().__init__()
        self.base=base.eval().requires_grad_(False)
        self.control=control
        # For the width-only control, give the same reader architecture
        # fixed deterministic pseudo-inputs carrying only the original code.
        self.extra=Reader21()
        self.coeff=nn.Sequential(nn.Linear(100,96),nn.SiLU(),nn.Linear(96,12))
        nn.init.zeros_(self.coeff[-1].weight)
        nn.init.zeros_(self.coeff[-1].bias)

    def train(self,mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def read(self,hand):
        c=self.base.reader(*hand)
        if self.control:
            # Four spatial quadrants in each pseudo-image channel.
            pseudo=F.interpolate(c.reshape(-1,1,2,2),size=hand[0].shape[-2:],mode="nearest")
            hand=(pseudo.expand(-1,3,-1,-1),c[:,:,None].expand(-1,-1,5),c[:,None].repeat(1,16,96))
        return torch.cat([c,self.extra(*hand)],1)

    def response(self,code,v,f_place):
        check(code.shape[1:]==(8,),"Reader mismatch")
        c,e=code.split(4,dim=1)
        c=c.detach().contiguous()  # Preserve the original four-wide inference stride.
        f=f_place.detach()
        old=self.base.score(c,v,f)
        a=self.coeff(torch.cat([c,v[1],f],1)).reshape(-1,3,4)
        return old+(a*e[:,None]).sum(-1)

    def forward(self,hand,images,f_place):
        code=self.read(hand)
        return self.response(code,self.base.encode_fixture(*images),f_place),code
