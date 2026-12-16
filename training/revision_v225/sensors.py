"""Shared camera, proprioception and intervention features. No simulator, study roles or outcomes."""
import numpy as np
import torch
from training.revision_v2.contracts import DEST,ControlV2,fingers,check
from training.revision_v2 import features
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.sensors import pickup_frame,images
from training.revision_v21.views import Views21,fixture_batch
from training.revision_v22.contracts import Observation22,PANEL
from training.revision_v224 import worker
from training.revision_v224.common import SEEDS


def tensor(x):
    return torch.tensor(x,dtype=torch.float32)


def body(history,previous):
    """The same 71 values at each real exposure, including cold starts."""
    check(history.shape==(5,9) and previous.shape==(9,),'Invalid joint evidence')
    q=history[-1]
    pose=features.robot(q)[0]
    gap=float(q[7:].sum())
    distance=float(np.linalg.norm(pose[:2]-np.array(DEST[:2])))
    # Continuous descriptors preserve boundary uncertainty. No option, true pose or stage.
    cues=[gap/.08,distance/.35,float(pose[2])/.2,
          float(np.linalg.norm(q[:7]-history[0,:7]))*5,float(previous[7:].sum())/.08]
    x=np.r_[history.ravel(),previous,pose,cues,np.ones(5),0.].astype(np.float32)
    check(x.shape==(71,) and np.isfinite(x).all(),'Invalid proprioception')
    return x


def summary(pred,mode):
    """Predictions only. Exchange just the imagined detail for the causal comparison."""
    values=pred['arms']
    use='combined' if mode=='main' else mode
    checks=('combined','slow','direct','fast','shuffled','blind','command')
    check(use in checks and use in values,'Unavailable comparator')
    n=len(values[use])
    factor=tensor([960.,80.,200.,480.,1.,1.,960.,1.,1.,1.,1.,1.])
    main=tensor(values[use])/factor
    out=torch.cat([main,tensor(values['slow'])/factor,tensor(values['direct'])/factor,
                   tensor(pred['events'])/480.,tensor(pred['state'])[:,:26]],1)
    check(out.shape==(n,64) and torch.isfinite(out).all(),'Unrecognized prediction')
    return out


@torch.no_grad()
def fixture(net,ws):
    # The only part of this view crossing into B is the rectified nest.
    view=Views21.observe(ws,np.zeros_like(ws))
    x,y=fixture_batch(net,[view])
    return x[0].cpu(),y[0].cpu()


def hand(crop,history,patch):
    check(crop.shape==(128,128,3) and patch.shape==(384,4,4),'Hand-only evidence')
    return (torch.from_numpy(crop.copy()).permute(2,0,1).float()/255.,
            tensor(fingers(history,np.arange(5),4)),patch.flatten(1).T.contiguous().cpu())


def encode_menu(service,o,legacy,j):
    check(type(o) is Observation22 and o.tick==o.exposure and j in (0,1),'Entry required')
    if j==0:
        xyz,axis=pickup_frame(o.workspace,o.wrist,o.history[-1])
        local=dict(tab_xyz=xyz,tab_axis=axis)
        goals=np.stack([grasp_goal(local,a) for a in PANEL])
    else:goals=np.array([DEST],np.float32)
    a,b=((0,1),(1,2))[j]
    pix=images(o.workspace,o.wrist)
    packet=ControlV2(o.history,o.previous,pix[b],pix[a],o.tick,o.exposure,j,goals[0])
    wire=worker.encode(packet,features.wrist_points(o.wrist),goals)
    result=service.read(wire)
    return dict(intent=tensor(result['goal']),key=legacy[:2].flatten().cpu(),
        predictions=[result['seeds'][str(k)] for k in SEEDS],input=result['observation'])


@torch.no_grad()
def measured(net,o):
    check(type(o) is Observation22 and o.exposure==o.tick,'Fresh entry')
    crops=images(o.workspace,o.wrist)
    patch=features.patches(net,crops).cpu()
    return dict(visual=patch.mean((-1,-2)),image=torch.from_numpy(crops[2].copy()),
                body=tensor(body(o.history,o.previous)),hand=hand(crops[2],o.history,patch[2]),
                fixture=fixture(net,o.workspace),patch=patch)
