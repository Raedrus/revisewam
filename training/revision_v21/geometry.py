"""Independent stereo handoff observations from public calibration and RGB.

Fit the *same visible edge* in two simultaneous views. The far end is only
used when visible in the wrist. Neither the requested pickup nor the fixture
is an input. The contact-free nominal dimensions are 90 by 24 by 12 mm.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
from training.revision_v2.sensors import workspace_camera,wrist_camera,tip_pose,_triangulate
from training.revision_v2.contracts import array,check


class Unseen(ValueError):
    pass


def unit(x):
    n=np.linalg.norm(x)
    if n<1.e-8:
        raise Unseen("degenerate")
    return x/n


def polygon(rgb):
    array(rgb,(960,1280,3),np.uint8)
    m=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(10,60,64),(20,255,255))
    cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        raise Unseen("no_color_region")
    c=max(cs,key=cv2.contourArea)
    x,y,w,h=cv2.boundingRect(c)
    if min(x,y)<=0 or x+w>=1280 or y+h>=960:
        raise Unseen("truncated")
    if cv2.contourArea(c)<300:
        raise Unseen("small")
    p=cv2.approxPolyDP(c,2.,True).reshape(-1,2)
    # Store coordinates at pixel centres.
    return p.astype(np.float64)+.5


def edge(p,cam,tip,hand,near=True):
    centre=cam.project(tip)
    tang=unit(cam.project(tip-.01*hand[:,1])-centre)
    normal=np.array([-tang[1],tang[0]])
    if normal@(cam.project(tip+.01*hand[:,0])-centre)<0:
        normal=-normal
    if not near:
        normal=-normal
    scale=np.linalg.norm(cam.project(tip-.010*hand[:,1])-centre)
    candidates=[]
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        if (b-a)@tang<0:
            a,b=b,a
        length=np.linalg.norm(b-a)
        if length<.6*scale or unit(b-a)@tang<.90:
            continue
        midpoint=(a+b)/2
        candidates.append(((midpoint-centre)@normal,a,b))
    if not candidates:
        raise Unseen("no_common_edge")
    _,a,b=max(candidates,key=lambda k:k[0])
    if max(p@normal)-((a+b)/2)@normal>max(4.,.15*scale):
        raise Unseen("edge_obstructed")
    return np.stack((a,b))


def intersect(ws,wr,a,b):
    def ray(cam,pt):
        return unit(cam.R@np.linalg.solve(cam.K,np.r_[pt,1.]))
    if np.linalg.norm(np.cross(ray(ws,a),ray(wr,b)))<.08:
        raise Unseen("low_parallax")
    point,dist=_triangulate(ws,a,wr,b)
    if any((point-c.eye)@c.R[:,2]<=0 for c in (ws,wr)):
        raise Unseen("behind_camera")
    if dist>.0018 or max(np.linalg.norm(c.project(point)-v) for c,v in ((ws,a),(wr,b)))>3.0:
        raise Unseen("reprojection")
    return point,float(dist)


@dataclass(frozen=True,slots=True)
class HoldObservation:
    centre: np.ndarray
    axis: np.ndarray
    near_midpoint: np.ndarray
    stereo_error_mm: float
    edge_length_mm: float
    pitch_deg: float
    reprojection_px: float


def solve(ws,wr,tip,rot,near_ws,near_wr,far_wr):
    pts,errors=zip(*(intersect(ws,wr,a,b) for a,b in zip(near_ws,near_wr)))
    a,b=pts
    length=np.linalg.norm(b-a)
    if not .009<=length<=.023:
        raise Unseen("inconsistent_span")
    m=(a+b)/2
    v=unit(b-a)
    if v@(-rot[:,1])<.92:
        raise Unseen("edge_orientation")
    x=unit(np.cross(v,-rot[:,2]))
    up=unit(np.cross(x,v))
    # The clipped end need not be symmetric. Infer its lateral offset instead
    # of fixing it from a simulator hull. Pitch is free in both directions.
    def geometry(p):
        shift,pitch=p
        along=x*np.cos(pitch)+up*np.sin(pitch)
        high=up*np.cos(pitch)-x*np.sin(pitch)
        end=m+shift*.001*v
        return end,along,high
    def error(p):
        end,along,high=geometry(p)
        return wr.project(end-.090*along+.012*high)-far_wr.mean(0)
    fit=least_squares(error,[0.,0.],bounds=([-6.,-.35],[6.,.35]),max_nfev=20)
    err=float(np.linalg.norm(fit.fun))
    if not fit.success or err>2. or np.linalg.cond(fit.jac*np.array([1.,.02]))>100:
        raise Unseen("unresolved_far_edge")
    end,axis,high=geometry(fit.x)
    centre=end-.045*axis+.006*high
    return HoldObservation(centre,axis,m,max(errors)*1000.,1000.*length,
                           float(np.rad2deg(fit.x[1])),err)


def measure(workspace,wrist,q):
    array(q,(9,))
    ws=workspace_camera(1280,960)
    wr=wrist_camera(ws,q)
    tip,rot,_=tip_pose(q)
    pw=polygon(wrist)
    ps=polygon(workspace)
    near_ws=edge(ps,ws,tip,rot)
    near_wr=edge(pw,wr,tip,rot)
    far_wr=edge(pw,wr,tip,rot,False)
    # The fixed hand housing can hide the top end. Reject a boundary that
    # abuts a broad neutral band rather than extrapolating an invisible end.
    y=int(np.floor(far_wr[:,1].mean()))
    if y<4:
        raise Unseen("far_clipped")
    roi=wrist[y-4:y,340:940].astype(float)
    if np.mean((np.ptp(roi,axis=-1)<10)&(roi.mean(-1)>140))>.88:
        raise Unseen("housing_occlusion")
    return solve(ws,wr,tip,rot,near_ws,near_wr,far_wr)
