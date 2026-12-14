"""Offline option-to-motor adapter. Produces proposals only, with no simulator interface."""
import numpy as np
import torch
from training.revision_v2.contracts import DEST,PickupV2,check,array
from training.revision_v2.sensors import images,pickup_frame
from training.revision_v2.control_data import grasp_goal
from training.revision_v2.features import robot,vision,wrist_points
from training.revision_v2.policy import tensor
from .model import OPTIONS,Reading


class ShadowController:
    """Route a synchronized observation to a frozen actor with a fresh recurrent state."""
    def __init__(self,selector,actors,backbone):
        self.selector=selector
        self.actors={OPTIONS[x.skill]:x for x in actors}
        check(set(self.actors)==set(OPTIONS[:3]),"Missing actor")
        self.backbone=backbone

    @torch.inference_mode()
    def propose(self,workspace,wrist,q,previous,intent):
        check(type(intent) is PickupV2,"Missing pickup intent")
        array(previous,(9,))
        evidence=Reading(images(workspace,wrist),q)
        choice=self.selector.decide(evidence)
        if choice.option in ("stop","abstain"):
            return choice,None
        actor=self.actors[choice.option]
        # The selector has already chosen before any stage-specific transform.
        if choice.option=="grasp":
            xy,axis=pickup_frame(workspace,wrist,q[-1])
            goal=grasp_goal(dict(tab_xyz=xy,tab_axis=axis),intent)
        else:
            goal=np.asarray(DEST,np.float32)
        pair={"grasp":[0,1],"carry":[1,2],"place":[3,2]}[choice.option]
        desc,spatial=vision(self.backbone,evidence.rgb[pair][None])
        feat=actor.encode_vision(tensor(desc),tensor(spatial))
        pose,_,inverse=robot(q[-1])
        target=tensor(goal)[None]
        ctx=actor.context(tensor(wrist_points(wrist))[None],tensor(pose)[None],target)
        b,_=actor.observe(tensor(q[-1])[None,None],tensor(previous)[None,None],
            tensor(pose)[None,None],tensor(np.zeros(6))[None,None],tensor(q[-1]-q[-2])[None,None],
            tensor([[0]]),feat[:,None],ctx[:,None],None)
        u,event=actor.decode(b[:,0],target,tensor(inverse)[None])
        return choice,torch.cat((u.flatten(),event.flatten(),b.flatten())).cpu().numpy()

