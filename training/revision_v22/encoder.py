"""One frozen DINO weight set, cached by exact exposure and preprocessing route."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from training.revision_v2.contracts import check,digest
from training.revision_v2.features import patches,DINO_SHA,robot
from training.revision_v21.views import Views21,fixture_batch
from .contracts import Observation22


@dataclass(frozen=True)
class Exposure:
    legacy:torch.Tensor        # 4 x 384 x 4 x 4
    hand:torch.Tensor          # 3 x 128 x 128
    local:torch.Tensor         # 3 x 128 x 192
    context:torch.Tensor       # 16 x 24 x 384

    def pickup(self):
        return self.legacy[:2].reshape(1,12288).detach().clone()

    def hand_reader(self,finger):
        check(finger.shape==(4,5) and not finger.requires_grad,'Hand-only derived history')
        return self.hand[None],finger[None],self.legacy[2].flatten(1).T[None].contiguous()


class SensorCache:
    """Separate actor-compatibility and rectangular paths. No hidden inter-episode state."""
    def __init__(self,net,weight_hash):
        check(weight_hash==DINO_SHA and not net.training and not any(p.requires_grad for p in net.parameters()),
              'Unfrozen feature source')
        self.net=net
        self.clear()

    def clear(self):
        self.key=None
        self.data=None
        self.previous=None

    @torch.no_grad()
    def read(self,o):
        check(type(o) is Observation22,'Typed packet only')
        if self.previous is None:
            check(o.tick==o.exposure==0,'Fresh synchronized start')
        else:
            check(o.tick==self.previous+1,'Out-of-order exposure')
        key=(DINO_SHA,'views21/native-rect/fp32',o.exposure,
             digest(o.workspace.tobytes()),digest(o.wrist.tobytes()))
        if o.exposure!=o.tick:
            check(self.key==key,'Stale or substituted camera')
        else:
            views=Views21.observe(o.workspace,o.wrist)
            legacy=patches(self.net,views.legacy())
            local,context=fixture_batch(self.net,[views])
            hand=torch.from_numpy(views.hand).to(legacy.device).permute(2,0,1).float()/255.
            self.data=Exposure(legacy,hand,local[0],context[0])
            self.key=key
        self.previous=o.tick
        return self.data


def proprio(o,flags):
    check(type(o) is Observation22 and type(flags) is tuple and len(flags)==5 and
          all(type(x) is bool or x is None for x in flags),'Expected five causal predicates')
    pose=robot(o.history[-1])[0]
    return np.r_[o.history.ravel(),o.previous,pose,[bool(x) for x in flags],
                 [x is not None for x in flags],o.tick-o.exposure].astype(np.float32)


class TaskEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.scene=nn.Sequential(nn.LayerNorm(1536),nn.Linear(1536,64),nn.SiLU())
        self.detail=nn.Sequential(nn.Conv2d(3,24,5,2,2),nn.SiLU(),nn.Conv2d(24,48,3,2,1),
                      nn.SiLU(),nn.Conv2d(48,48,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d(1),
                      nn.Flatten(),nn.LayerNorm(48))
        self.sense=nn.Sequential(nn.Linear(71,48),nn.LayerNorm(48),nn.SiLU())

    def forward(self,visual,hand,body):
        n,t=body.shape[:2]
        check(body.shape==(n,t,71) and visual.shape==(n,t,4,384)
              and hand.shape==(n,t,3,128,128),'Input shape')
        check(all(x.isfinite().all() and not x.requires_grad for x in (body,visual,hand)),
              'Detached sensor packets only')
        return torch.cat([self.scene(visual.flatten(2)),self.detail(hand.flatten(0,1)).reshape(n,t,48),
                          self.sense(body)],-1)
