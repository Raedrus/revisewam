"""Aligned camera evidence. Keep the native rectangular rectification for re-encoding."""
from dataclasses import dataclass
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from training.revision_v2.contracts import DEST,array,check
from training.revision_v2.sensors import resize,workspace_camera


def transform():
    cam=workspace_camera(1280,960)
    points=np.asarray([[-80,-52],[80,-52],[80,52],[-80,52]])*.001+np.asarray(DEST[:2])
    src=np.float32([cam.project(np.r_[pt,.0085]) for pt in points])
    dst=np.float32([(0,0),(383,0),(383,255),(0,255)])
    return cv2.getPerspectiveTransform(src,dst)


@dataclass(frozen=True,slots=True)
class Views21:
    pickup: np.ndarray
    wide: np.ndarray
    hand: np.ndarray
    nest: np.ndarray
    homography: np.ndarray

    def __post_init__(self):
        for x in (self.pickup,self.wide,self.hand):
            array(x,(128,128,3),np.uint8)
        array(self.nest,(256,384,3),np.uint8)
        array(self.homography,(3,3),np.float64)
        check(np.array_equal(self.homography,transform()),"Unregistered camera")

    @classmethod
    def observe(cls,workspace,wrist):
        for x in (workspace,wrist):
            array(x,(960,1280,3),np.uint8)
        proj=transform()
        return cls(resize(workspace,(260,260,620,620)),resize(wrist,(192,288,1088,864)),
                   resize(wrist,(384,307,896,538)),cv2.warpPerspective(workspace,proj,(384,256)),proj)

    def legacy(self):
        return np.stack((self.pickup,self.wide,self.hand,resize(self.nest)))


@torch.no_grad()
def fixture_batch(net,views):
    check(all(type(x) is Views21 for x in views) and not net.training and
          not any(p.requires_grad for p in net.parameters()),"Require frozen patch encoder and native raster")
    x=torch.as_tensor(np.stack([x.nest for x in views]),device=next(net.parameters()).device)
    rgb=x.float().permute(0,3,1,2)/255.
    local=F.interpolate(rgb,(128,192),mode="area")
    context=F.interpolate(rgb,(224,336),mode="bicubic",align_corners=False,antialias=True).clamp(0,1)
    context=(context-context.new_tensor([.485,.456,.406])[None,:,None,None])/context.new_tensor(
        [.229,.224,.225])[None,:,None,None]
    tok=net.forward_features(context)["x_norm_patchtokens"]
    check(tok.shape==(len(views),384,384),"Special tokens or camera geometry mismatch")
    return local,tok.reshape(-1,16,24,384)
