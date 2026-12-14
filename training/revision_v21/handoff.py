"""Deployable handoff observation. Only wrist, workspace and joint packets enter.

No requested offset, progress counter, current actor, predicted value, oblique
image, reference measurement or data-collection key is accepted here.
"""
import math
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import array,check,DEST
from training.revision_v2.sensors import tip_pose,workspace_camera,finger_gap_m
from training.revision_v2.features import patches


def evidence(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,(10,60,62),(21,255,255))
    valid=bool(np.count_nonzero(mask)>=250 and rgb.std()>8.)
    return mask,valid


def windows(wrist,workspace,history):
    array(history,(5,9))
    for v in (wrist,workspace):
        array(v,(960,1280,3),np.uint8)
    tip,rot,_=tip_pose(history[-1])
    u,v=np.rint(workspace_camera(1280,960).project(tip)).astype(int)
    # Background in the workspace could reveal the fixture. Keep only orange
    # foreground inside a hand-centred 320 px square with no rack RGB.
    box=np.zeros((320,320,3),np.uint8)
    x,y=u-160,v-160
    left,top,right,bottom=max(0,x),max(0,y),min(1280,x+320),min(960,y+320)
    if right>left and bottom>top:
        box[top-y:bottom-y,left-x:right-x]=workspace[top:bottom,left:right]
    mask,sv=evidence(box)
    box[mask==0]=0
    region=wrist[176:880,288:992]
    mask,wv=evidence(region)
    loc=np.nonzero(mask)[0]
    clipped=bool(len(loc) and (loc.min()+176<333 or loc.max()>=702))
    # Neither an obscured wrist edge nor a missing camera can certify depth.
    # Expose camera health separately to distinguish degraded observations.
    wrist_view=cv2.resize(region,(128,128),interpolation=cv2.INTER_AREA)
    ws_view=cv2.resize(box,(128,128),interpolation=cv2.INTER_AREA)
    detail=cv2.resize(region[:,208:496],(48,112),interpolation=cv2.INTER_AREA)
    joints=(history[:,7:].reshape(-1)-.012)*500
    pose=np.r_[joints,(tip[2]-.09)*100.,rot[:,:2].ravel()]
    return (np.stack([wrist_view,ws_view]),detail,
            np.array([wv,sv,clipped],np.float32),pose.astype(np.float32))


def tensors(net,packets,device="cuda"):
    views,detail,valid,pose=map(np.stack,zip(*(windows(*r) for r in packets)))
    tokens=patches(net,views.reshape(-1,128,128,3)).reshape(-1,2,384,4,4).clone()
    return (tokens.to(device),torch.tensor(detail,device=device).permute(0,3,1,2).float()/255.,
            torch.tensor(valid,device=device),torch.tensor(pose,device=device))


class MultiViewHandoff21(nn.Module):
    """Compact model of measured hold. The control never sees workspace data."""
    def __init__(self,wrist_only=False):
        super().__init__()
        self.wrist_only=wrist_only
        self.patch=nn.Sequential(nn.Conv2d(384,12,1),nn.SiLU(),nn.Flatten(),nn.Linear(192,24))
        self.detail=nn.Sequential(nn.Conv2d(3,8,5,3,2),nn.SiLU(),nn.Conv2d(8,12,3,2,1),
                       nn.SiLU(),nn.AdaptiveAvgPool2d((8,3)),nn.Flatten(),nn.Linear(288,24))
        self.net=nn.Sequential(nn.Linear(92,64),nn.SiLU(),nn.Dropout(.08),
                               nn.Linear(64,32),nn.SiLU(),nn.Linear(32,11))

    def forward(self,tokens,detail,valid,pose):
        check(tokens.shape[1:]==(2,384,4,4) and valid.shape[1:]==(3,) and pose.shape[1:]==(17,),
              "Unexpected handoff packet")
        gate=valid.clone()
        if self.wrist_only:
            gate[:,1]=0
        elif self.training:
            gate[:,1]*=(torch.rand_like(gate[:,1])>.18).float()
        tok=self.patch(tokens.flatten(0,1)).reshape(-1,2,24)*gate[:,:2,None]
        feat=self.detail(detail)*gate[:,:1]
        out=self.net(torch.cat([tok.flatten(1),feat,gate,pose],dim=1))
        return dict(centre=out[:,:3],logsd=out[:,3:6].clamp(-2.5,2.5),
                    axis=F.normalize(out[:,6:9],dim=1),visible=out[:,9],held=out[:,10])


def loss(pred,centre,axis,pose_known,held):
    has_label=held>=0
    zero=pred["centre"].sum()*0
    vis=F.binary_cross_entropy_with_logits(pred["visible"],pose_known.float())
    possession=F.binary_cross_entropy_with_logits(pred["held"][has_label],held[has_label]) if has_label.any() else zero
    pose=zero
    if pose_known.any():
        selected=pred["logsd"][pose_known]
        err=(pred["centre"][pose_known]-centre[pose_known])*torch.exp(-selected)
        nll=(selected+F.smooth_l1_loss(err,torch.zeros_like(err),reduction="none")).mean()
        angle=(1-(pred["axis"][pose_known]*axis[pose_known]).sum(1)).mean()
        pose=nll+2*angle
    return vis+possession+pose


def location(q,centre_mm):
    tip,rot,_=tip_pose(q)
    absolute=tip+rot@(np.asarray(centre_mm)*[1.,-1.,-1.])*.001
    return float(1000*np.linalg.norm(absolute[:2]-np.asarray(DEST[:2])))


def gate(q,distance,threshold=10.):
    return bool(abs(tip_pose(q)[0][2]-.09)<=.010 and
                .018<=finger_gap_m(q)<=.030 and distance<=threshold)


def decision(q,pred,valid,cal,wrist_only=False):
    """Fail closed if an observation is invalid, clipped or uncalibrated."""
    w,s,clip=valid
    if not w or (not s and not wrist_only) or clip or cal is None:
        return None
    if pred["visible"]<cal["threshold"] or pred["held"]<.5:
        return None
    d=location(q,pred["centre_mm"])
    radius=float(np.linalg.norm(pred["sd_mm"]))*cal["factor"]
    check(math.isfinite(radius) and radius>=0,"Invalid calibrated uncertainty")
    if d+radius<=10:
        return gate(q,d)
    if d-radius>10:
        return False
    return None
