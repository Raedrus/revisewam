"""Frozen vision and calibrated sensor features, shared online and offline."""
import os
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from scipy.spatial.transform import Rotation

from .contracts import check,digest
from .sensors import tip_pose,hand_kinematics,TIP_OFFSET,TOP_DOWN

HUB=Path.home()/".cache/torch/hub"
DINO_SHA="b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"


def dino():
    os.environ["XFORMERS_DISABLED"]="1"
    p=HUB/"checkpoints/dinov2_vits14_pretrain.pth"
    check(digest(p)==DINO_SHA,"Changed visual weights")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(69310)
        net=torch.hub.load(str(HUB/"facebookresearch_dinov2_main"),"dinov2_vits14",source="local",pretrained=False)
        net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
    return net.cuda().eval().requires_grad_(False)


@torch.inference_mode()
def patches(net,views):
    check(views.dtype==np.uint8 and views.shape[1:]==(128,128,3),"Expected model crops")
    t=torch.from_numpy(np.ascontiguousarray(views)).to("cuda").permute(0,3,1,2).float()/255.
    t=F.interpolate(t,size=224,mode="bicubic",align_corners=False).clamp(0,1)
    t=(t-t.new_tensor([.485,.456,.406])[None,:,None,None])/t.new_tensor([.229,.224,.225])[None,:,None,None]
    token=net.forward_features(t)["x_norm_patchtokens"].transpose(1,2).reshape(-1,384,16,16)
    return F.avg_pool2d(token,4)


def scene_key(tokens):
    check(tokens.shape==(2,384,4,4),"Two-view key")
    flat=tokens.reshape((2,-1)).astype(np.float64)
    n=np.linalg.norm(flat,axis=1,keepdims=True)
    check(np.isfinite(n).all() and (n>0).all(),"Invalid key")
    return (flat/n).ravel()/np.sqrt(2.)


def wrist_points(wrist):
    """Pixel coordinates only. No geometry, motion parameters or simulator labels."""
    mask=cv2.inRange(cv2.cvtColor(wrist,cv2.COLOR_RGB2HSV),(12,60,85),(20,255,255))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(7,np.float32)
    curve=max(contours,key=cv2.contourArea)
    h,w=mask.shape
    x,y,a,b=cv2.boundingRect(curve)
    return np.asarray([x/w,(x+a)/w,y/h,(y+b)/h,b/h,cv2.contourArea(curve)/(w*h),1],np.float32)


def robot(q):
    """Pose and local differential kinematics, independent of the skill and goal."""
    pos,R,J=hand_kinematics(q)
    xyz=pos+R@TIP_OFFSET
    rot=Rotation.from_matrix(R@TOP_DOWN.T).as_rotvec()
    # Velocity of the fingertip relative to velocity of the hand origin.
    J[:3]+=np.cross(J[3:].T,R@TIP_OFFSET).T
    pinv=np.linalg.solve(J@J.T+(.03**2)*np.eye(6),J).T
    return np.r_[xyz,rot].astype(np.float32),J.astype(np.float32),pinv.astype(np.float32)


def compact(frames):
    """Each view has a low-resolution spatial path. All values are camera-derived."""
    return np.stack([np.stack([cv2.resize(v,(16,16),interpolation=cv2.INTER_AREA) for v in pair])
                     for pair in frames]).transpose(0,1,4,2,3).reshape(len(frames),6,16,16)


@torch.inference_mode()
def vision(net,frames):
    check(frames.shape[1:]==(2,128,128,3),"Wrong stage views")
    d=[]
    for i in range(0,len(frames),12):
        x=frames[i:i+12].reshape(-1,128,128,3)
        d.append(patches(net,x).mean((-1,-2)).reshape(-1,768).cpu().numpy())
    return np.concatenate(d), compact(frames)

