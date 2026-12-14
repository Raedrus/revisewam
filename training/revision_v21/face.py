"""RGB-only calibrated top-face triangulation and review. No project runtime imports."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .inspector_rgb import BOXES,SHAPE,descriptor,evaluate

THETA=np.arange(120)*np.pi/60.
DIR=np.stack([np.cos(THETA),np.sin(THETA)])
BOUNDS=([-65.,-40.,0.,-40.,-35.,-35.,.2,.2],[65.,40.,80.,40.,35.,35.,8.,11.])


def top_outline(rgb,crop):
    y0,y1,x0,x1=crop
    p=cv2.cvtColor(rgb[y0:y1,x0:x1],cv2.COLOR_RGB2HSV)
    # The upper face is lighter and less saturated than the vertical edges.
    # A global illumination multiplier changes value much more than saturation.
    mask=cv2.inRange(p,(17,89,50),(20,110,255))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c=max(contours,key=cv2.contourArea)
    x,y,w,h=cv2.boundingRect(c)
    if cv2.contourArea(c)<600 or min(x,y,x1-x0-x-w,y1-y0-y-h)<2:
        return None
    uv=cv2.convexHull(c).reshape(-1,2).astype(float)+[x0+.5,y0+.5]
    return np.max(uv@DIR,axis=0)


def project(p,matrices):
    # Public 90 x 24 mm footprint, two chamfer sizes treated as unknowns.
    a,b=p[6:]
    xy=[[-45+a,-12],[45-a,-12],[45,-12+a],[45,12-b],[45-b,12],[-45+a,12],[-45,12-a],[-45,-12+a]]
    R=Rotation.from_euler("ZYX",p[3:6],degrees=True).as_matrix()
    corners=np.asarray(xy)@R[:,:2].T+p[:3]
    pixels=np.column_stack((corners,np.ones(8)))@matrices.transpose(0,2,1)
    if np.min(pixels[:,:,2])<=0:
        raise ValueError("Behind camera")
    projected=pixels[:,:,:2]/pixels[:,:,2:]
    return np.max(projected@DIR,axis=1),corners[:,2]


def solve(outlines,matrices):
    if any(a is None for a in outlines):
        return None
    data=np.stack(outlines)
    def residual(p):
        return project(p,matrices)[0]-data
    def cost(p):
        e=residual(p)
        # Unseen boundaries can lie behind a guide. An observed pixel beyond
        # the silhouette contradicts a proposed shape.
        return np.where(e>0.,.65*e,e).ravel()
    def final(p):
        z=residual(p)
        return np.where(z>0.,.75*z,z).ravel()
    initial=np.array([0.,0.,20.,0.,0.,0.,3.,5.])
    fit=least_squares(cost,initial,bounds=BOUNDS,x_scale="jac",loss="soft_l1",f_scale=1.5,max_nfev=60)
    fine=least_squares(final,fit.x,bounds=BOUNDS,x_scale="jac",loss="cauchy",f_scale=.85,max_nfev=60)
    p=fine.x
    e=residual(p)
    support=np.mean(np.abs(e)<2.,axis=1)
    outside=np.quantile(np.maximum(-e,0.),.95,axis=1)
    if not fine.success or min(support)<.4 or max(outside)>3.:
        return None
    _,heights=project(p,matrices)
    return np.r_[p[:6],heights.min(),heights.max(),support]


def read(rgb,matrices):
    if type(rgb) is not np.ndarray or rgb.shape!=SHAPE or rgb.dtype!=np.uint8:
        raise ValueError("Require four native camera images")
    return solve([top_outline(frame,box) for frame,box in zip(rgb[2:],BOXES,strict=True)],matrices)


def displacement(p,reference):
    extra=max(0.,(p[7]-p[6])-reference[1])
    return float(max(extra,abs(p[2]-reference[0])+.5*extra))


def decide(base,pose,reference):
    if base not in ("s","m","u"):
        raise ValueError("Unknown broad call")
    if base=="m":
        return "m"
    if pose is None:
        return "u"
    margin=displacement(pose,reference)
    if margin>1.5+reference[2]:
        return "m"
    if base=="s" and margin<1.5-reference[2]:
        return "s"
    return "u"


def assess(rgb,model,matrices,reference):
    if model["use_mm"][0]!=0 or np.any(model["weights"][:,1:]!=0.):
        raise ValueError("Visual-only payload required")
    z=descriptor(rgb)
    base=evaluate(z,model)[0].decode()
    pose=read(rgb,matrices) if z is not None else None
    return base,decide(base,pose,reference),pose
