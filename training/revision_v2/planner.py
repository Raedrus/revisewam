"""Pre-contact planner. No post-contact evidence or intervention-selection labels."""
from dataclasses import dataclass
import math
import torch
from .contracts import GOALS,DEST,PickupV2,check
from training.world_model.models_v2 import STATE


def common_candidates(n,seed):
    check(n>=3,"Too few candidates")
    points=list(GOALS[:3])
    if n>3:
        samples=torch.quasirandom.SobolEngine(2,scramble=True,seed=seed).draw(n-3,dtype=torch.double)
        points.extend((float(x)*44-12,float(z)*4+13) for x,z in samples)
    return tuple(PickupV2(*a) for a in points)


def joint(survival,placement):
    check(survival.shape[-1]==3 and placement.shape[-1]==2,"Wrong factorization")
    logits=torch.cat((survival,placement),-1)
    check(torch.isfinite(logits).all(),"Invalid logits")
    return logits.double().sigmoid().prod(-1)


def tail(survival,conditional,uncertainty,alpha,cost):
    check(0<alpha<=1 and cost>=0 and (conditional>=0).all() and (conditional<=1).all()
          and (survival>=0).all() and (survival<=1).all() and (uncertainty>=0).all(),"Bad utility")
    k=math.ceil(alpha*conditional.shape[-1])
    return survival*conditional.sort().values[...,:k].mean(-1)-cost*uncertainty.mean(-1)


@dataclass(frozen=True)
class Initial:
    x0: torch.Tensor
    pickup_frame: torch.Tensor
    pooled: torch.Tensor
    v: torch.Tensor


class CorePlanner:
    def __init__(self,base,forecast,score):
        self.base=base.eval()
        self.forecast=forecast.eval()
        self.score=score.eval()

    @torch.inference_mode()
    def decide(self,initial,candidates,contexts):
        check(type(initial) is Initial and initial.x0.shape==(STATE,)
              and initial.pooled.shape==(768,) and initial.v.shape==(32,)
              and initial.pickup_frame.shape==(4,),"Bad initial evidence")
        check(len(set(candidates))==len(candidates)>0 and all(type(x) is PickupV2 for x in candidates),
              "Duplicate or unsupported candidates")
        n=len(candidates)
        ref=initial.x0
        millimetres=ref.new_tensor([[c.x,c.z] for c in candidates])
        norm=(millimetres-ref.new_tensor([10.,15.]))/ref.new_tensor([22.,2.])
        pos=initial.pickup_frame[:2]+.001*millimetres[:,:1]*initial.pickup_frame[2:]
        yaw=torch.atan2(initial.pickup_frame[3],initial.pickup_frame[2])
        cmd=torch.cat((pos,.001*millimetres[:,1:],yaw.expand(n,1),norm),-1)
        g=ref.new_tensor(DEST).expand(n,3)
        roll=self.base(ref.expand(n,-1),cmd,g)
        y=self.forecast(roll["z0"],roll["zL"],roll["zA"],initial.pooled.expand(n,-1),norm,g,contexts)
        q=self.score(y["arrival"],initial.v.expand(n,-1),g)
        p=joint(roll["survival"],q["logits"])
        # Abort is absorbing even on the second or third imagined command.
        for path in (roll["grasp"],roll["carry"],q["place"]):
            p=p.masked_fill(path["aborted"],0.)
        check(float(p.max())>0,"No viable first action")
        i=int(torch.argmax(p))
        return dict(index=i,goal=candidates[i],utility=p,grip=y,base=roll,placement=q)

