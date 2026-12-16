"""P1 with an optional learned, detached arrival feature. No teacher or simulator imports."""
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_v2.contracts import check,HORIZON
from training.revision_v21.actors import PlaceActor21


def predicted_frame(model,observation,goal):
    """Optical features in mm and degrees, public station in metres and radians."""
    p=np.asarray(observation,np.float64)
    check(p.shape==(6,) and np.isfinite(p).all() and np.asarray(goal).shape==(3,),
          'Invalid admission features')
    z=(p-model['mean'])/model['scale']
    i,j=np.triu_indices(6)
    delta=np.r_[z,z[i]*z[j]]@np.asarray(model['weight'])+model['bias']
    check(delta.shape==(6,) and np.isfinite(delta).all(),'Invalid prediction')
    return np.r_[goal[:2]+.001*delta[:2],.001*delta[2],np.deg2rad(delta[3:5]),
                 goal[2]+np.deg2rad(delta[5])].astype(np.float32)


class ReleaseActor(PlaceActor21):
    """Same P1 sensor encoder, recurrent state, parameter shapes, kinematic basis and jaw."""
    def __init__(self):
        super().__init__('P1')

    def head(self,b,goal,pinv,frame):
        # Only replace the coordinate reference in the existing pose-error features.
        # The six predictions never go to IK or the actuator as a desired command.
        pose=b[...,40:46]*self.pose_scale+self.pose_mean
        if frame is None:
            x=b[...,-2:-1]*self.pose_scale[:1]+self.pose_mean[:1]
            frame=torch.cat((x,goal[...,1:2],torch.zeros_like(pose[...,2:5]),goal[...,2:3]),-1)
        error=(pose-frame)/self.pose_scale
        code=torch.cat((error,torch.asinh(error*12)*.5),-1)
        h=self.trunk(torch.cat((b,code),-1))
        raw=self.motor(h).unflatten(-1,(HORIZON,8))
        arm=(raw[...,:6]*self.action_scale[:6])@pinv.transpose(-1,-2)
        arm=arm+F.pad(raw[...,6:7]*self.action_scale[6],(6,0))
        jaw_logit=6.*(raw[...,7]-.5625)
        jaw=.002+.038*torch.sigmoid(jaw_logit)
        return (torch.cat((arm,jaw[...,None]),-1),
                self.event(h).unflatten(-1,(HORIZON,3)),jaw_logit)

    def forward(self,x):
        visual=self.encode_vision(x['desc'],x['spatial'])[x['idx']]
        ctx=self.context(x['pixel'],x['xyz'][:,0],x['goal'])
        b,_=self.observe(x['q'],x['prev'],x['xyz'],x['velocity'],x['dq'],
                         x['age'],visual,ctx[:,None],x['opened'])
        frame=x['estimate'][:,None].detach() if 'estimate' in x else None
        return self.head(b,x['goal'][:,None].expand(-1,b.shape[1],-1),x['pinv'],frame)
