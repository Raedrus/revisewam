"""Post-finish checks. No predictions, commands or sensor offsets are exposed to the actors."""
import cv2
import numpy as np
from .contracts import DEST
from .sensors import tip_pose,finger_gap_m,wrist_camera,workspace_camera


def centre(rgb,q):
    """Fit a depth from two projected tab endpoints under a horizontal-hold assumption."""
    mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(12,60,85),(20,255,255))
    curves,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not curves:
        return None
    curve=max(curves,key=cv2.contourArea)
    x,y,w,h=cv2.boundingRect(curve)
    if cv2.contourArea(curve)<300 or min(x,y)<=0 or x+w>=1280 or y+h>=960:
        return None
    tip,rot,_=tip_pose(q)
    cam=wrist_camera(workspace_camera(1280,960),q)
    def project(dz):
        ends=np.stack([cam.on_plane([x+w/2,py],tip[2]+dz+z)
                       for py,z in ((y,.006),(y+h-1,-.006))])
        return ends,(ends[1]-ends[0])@rot[:,0]
    _,span0=project(0.)
    _,span1=project(.01)
    if abs(span1-span0)<1e-8:
        return None
    dz=(.09-span0)*.01/(span1-span0)
    if not -.020<=dz<=.010:
        return None
    pts,_=project(dz)
    return pts.mean(0)[:2]


def arrival(rgb,q):
    xy=centre(rgb,q)
    if xy is None:
        return None
    return bool(abs(tip_pose(q)[0][2]-.09)<=.010 and .018<=finger_gap_m(q)<=.030
                and np.linalg.norm(xy-np.array(DEST[:2]))<=.010)
