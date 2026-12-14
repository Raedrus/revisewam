"""Candidate sensor preprocessor for the next study. Not in any live bundle.

The clipping check should track a contiguous orange region between the fingers.
A disjoint colored rail at the crop boundary cannot truncate that region.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from training.revision_v2.contracts import array,check
from training.revision_v2.sensors import tip_pose,workspace_camera
from .handoff import evidence


@dataclass(frozen=True, slots=True)
class Foreground:
    mask: np.ndarray
    state: str
    area: int
    box: tuple | None
    distractors: int

    @property
    def clear(self):
        return self.state=="clear"


def component(crop,wrist=True):
    shape=(704,704,3) if wrist else (320,320,3)
    array(crop,shape,np.uint8)
    mask,complete=evidence(crop)
    # Missing rows are camera errors. An orange rectangle touching an
    # occluder with no valid pixels below it is never a visible endpoint.
    blank=(crop.max(2)==0)
    if not complete or np.any(blank.all(1)) or np.any(blank.all(0)):
        return Foreground(np.zeros_like(mask),"missing",0,None,int(np.count_nonzero(mask)))
    _,ids,stats,_=cv2.connectedComponentsWithStats(mask,8)
    order=sorted(range(1,len(stats)),key=lambda i:-int(stats[i,4]))
    check(order,"Foreground evidence was empty")
    k=order[0]
    x,y,w,h,n=map(int,stats[k])
    part=np.uint8(ids==k)*255
    side=int(mask.sum(dtype=np.int64)//255-n)
    reason="clear"
    if n<(3500 if wrist else 350):
        reason="small"
    elif len(order)>1 and stats[order[1],4]>.30*n:
        reason="ambiguous"
    elif wrist and not (x<352<x+w and y<300<y+h):
        reason="off_hand"
    elif min(x,y)<=1 or x+w>=shape[1]-1 or y+h>=shape[0]-1:
        reason="crop_edge"
    elif wrist and y+176<333:
        reason="housing"
    return Foreground(part,reason,n,(x,y,w,h),side)


def crop_pair(wrist,workspace,history):
    array(history,(5,9))
    for view in wrist,workspace:
        array(view,(960,1280,3),np.uint8)
    tip,rot,_=tip_pose(history[-1])
    u,v=np.rint(workspace_camera(1280,960).project(tip)).astype(int)
    box=np.zeros((320,320,3),np.uint8)
    if 160<=u<=1120 and 160<=v<=800:
        box[:]=workspace[v-160:v+160,u-160:u+160]
    region=wrist[176:880,288:992]
    return (region,box),(component(region),component(box,False)),(tip,rot)


def windows(wrist,workspace,history):
    """Fail closed on either missing view. A changed crop requires a new fit."""
    regions,parts,(tip,rot)=crop_pair(wrist,workspace,history)
    masked=[np.where(p.mask[:,:,None]>0,x,np.uint8(0)) for x,p in zip(regions,parts,strict=True)]
    visual=np.stack([cv2.resize(x,(128,128),interpolation=cv2.INTER_AREA) for x in masked])
    detail=cv2.resize(masked[0][:,208:496],(48,112),interpolation=cv2.INTER_AREA)
    valid=np.array([p.clear for p in parts]+[not parts[0].clear],np.float32)
    joints=(history[:,7:].reshape(-1)-.012)*500
    pose=np.r_[joints,(tip[2]-.09)*100.,rot[:,:2].ravel()]
    return visual,detail,valid,pose.astype(np.float32)
