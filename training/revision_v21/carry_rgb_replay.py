"""Reconstruct the fitted numbers from a fixed camera and encoder wire in a clean tree."""
import sys
import json
import numpy as np
import cv2
from training.revision_v2.contracts import DEST, check
from training.revision_v2.features import wrist_points
from training.revision_v2.sensors import tip_pose
from .geometry import Unseen
from .stereo import estimate

FRAME=(960,1280,3)
N=int(np.prod(FRAME))
BYTES=2*N+5*9*4


def decode(payload):
    check(type(payload) is bytes and len(payload)==BYTES,"Only two wrist images and five joint samples")
    lift=np.frombuffer(payload,np.uint8,count=N).reshape(FRAME)
    end=np.frombuffer(payload,np.uint8,count=N,offset=N).reshape(FRAME)
    h=np.frombuffer(payload,"<f4",offset=2*N).reshape(5,9)
    check(np.isfinite(h).all(),"Unknown joints")
    return lift,end,h


def sample(payload):
    lift,end,h=decode(payload)
    try:
        obs=estimate(end,np.zeros_like(end),h,wrist_only=True)
    except Unseen:
        return None
    if not obs.stable:
        return None
    tip,axes,_=tip_pose(h[-1])
    dx=(axes@(np.asarray(obs.parameters[:3])*[1.,-1.,-1.]))[0]
    target=1000.*DEST[0]-(1000.*tip[0]+dx)
    p=wrist_points(lift)
    # Explicit float32 arithmetic agrees with the original policy feature transform.
    x=[float((p[2]-np.float32(.37))*np.float32(18)),float((p[3]-np.float32(.72))*np.float32(6))]
    return x,float(target)


def replay(stream):
    samples=[]
    while True:
        payload=stream.read(BYTES)
        if not payload:
            break
        row=sample(payload)
        if row is not None:
            samples.append(row)
    check(18<=len(samples)<=24,"Practice sample count")
    features,target=zip(*samples)
    x,y=np.asarray(features),np.asarray(target)
    center=x.mean(0)
    scale=np.maximum(x.std(0),.01)
    z=(x-center)/scale
    # Independent least squares with explicit augmentation for the ridge prior.
    design=np.concatenate([z,np.eye(2)])
    slopes=np.linalg.lstsq(design,np.r_[y-y.mean(),0.,0.],rcond=None)[0]/scale
    return dict(n=len(samples),constant=[float(y.mean()),0.,0.],
                conditioned=np.r_[y.mean()-center@slopes,slopes].tolist())


def main():
    cv2.setNumThreads(1)
    def deny(event,args):
        if event in ("open","os.system","os.listdir","os.scandir","subprocess.Popen") or event.startswith("socket."):
            raise PermissionError(event)
    sys.addaudithook(deny)
    print(json.dumps(replay(sys.stdin.buffer),allow_nan=False))


if __name__=="__main__":
    main()
