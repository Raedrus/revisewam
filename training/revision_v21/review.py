"""The reviewer consumes only paired native RGB. No actor, state, scene or label inputs."""
from dataclasses import dataclass
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import array, check


@dataclass(frozen=True,slots=True)
class Review21:
    empty_near: np.ndarray
    empty_top: np.ndarray
    settled_near: np.ndarray
    settled_top: np.ndarray

    def __post_init__(self):
        for x in (self.empty_near,self.empty_top,self.settled_near,self.settled_top):
            array(x,(960,1280,3),np.uint8)


def letterbox(a,height=112,width=160):
    h,w=a.shape[:2]
    scale=min(height/h,width/w)
    nh,nw=round(h*scale),round(w*scale)
    y,x=(height-nh)//2,(width-nw)//2
    rgb=np.zeros((height,width,3),np.float32)
    valid=np.zeros((height,width,1),np.float32)
    rgb[y:y+nh,x:x+nw]=cv2.resize(a,(nw,nh),interpolation=cv2.INTER_AREA)/255.
    valid[y:y+nh,x:x+nw]=1
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    edge=np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0),cv2.Sobel(gray,cv2.CV_32F,0,1)).clip(0,1)
    return np.dstack([(rgb-.5)*valid,edge*valid[:,:,0],valid]).transpose(2,0,1)


def register(before,after,box):
    # Camera mounts and intrinsics are fixed. Check the identity registration on
    # static background pixels, excluding the entire central interaction region.
    y0,y1,x0,x1=box
    a=before[y0:y1,x0:x1]
    b=after[y0:y1,x0:x1]
    border=np.ones(a.shape[:2],bool)
    border[22:-22,22:-22]=False
    delta=np.mean(np.abs(a.astype(np.float32)-b),axis=-1)
    # The top edge can contain the arm. Robustly test the remaining static rim.
    consistency=float(np.mean(delta[border]<14.))
    supported=(min(a.std(),b.std())>5. and consistency>=.45)
    valid=bool(supported and (np.ptp(b,axis=-1)==0).mean()<.32)
    return np.stack((letterbox(a),letterbox(b))),[consistency,float(valid)]


def encode(packet):
    check(type(packet) is Review21,"Anonymous four-image packet required")
    near,qn=register(packet.empty_near,packet.settled_near,(344,674,364,890))
    top,qt=register(packet.empty_top,packet.settled_top,(190,520,660,1080))
    return np.stack((near,top)),np.asarray([qn,qt],np.float32)


class VisualJudge21(nn.Module):
    """One weight-sharing appearance stem across times and views, with local change features."""
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(5,12,5,2,2),nn.SiLU(),
                                nn.Conv2d(12,20,3,2,1),nn.SiLU())
        self.change=nn.Sequential(nn.Conv2d(82,32,3,2,1),nn.SiLU(),
            nn.Conv2d(32,32,3,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d((4,5)))
        self.head=nn.Sequential(nn.Linear(2*32*4*5+4,64),nn.SiLU(),nn.Dropout(.12),nn.Linear(64,3))

    def forward(self,x,quality):
        check(x.shape[1:]==(2,2,5,112,160) and quality.shape==(len(x),2,2),"Review batch")
        v=self.stem(x.flatten(0,2)).unflatten(0,(len(x)*2,2))
        a,b=v.unbind(1)
        match=(F.normalize(a,dim=1)*F.normalize(b,dim=1)).sum(1,keepdim=True)
        nearby=F.max_pool2d(match,3,1,1)
        features=torch.cat((a,b,b-a,(b-a).abs(),match,nearby),1)
        z=self.change(features).reshape(len(x),-1)
        return self.head(torch.cat((z,quality.flatten(1)),1))


def verdict(prob,quality,threshold):
    check(len(prob)==3 and np.isfinite(prob).all() and abs(float(np.sum(prob))-1)<1.e-4,"Invalid review score")
    if not np.asarray(quality)[:,1].all() or float(np.max(prob))<threshold:
        return "u"
    return ("s","m","u")[int(np.argmax(prob))]
