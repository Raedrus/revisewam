"""Single-view diagnostic inversion. All dimensions in mm, angles in degrees."""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from sim.wrist_mount import DEFAULT_WRIST,WRIST_MOUNTS,GRASP_CENTER_HAND_M

# Nominal chamfered workpiece, as in sim/rack_scene.py. No object state.
OUTLINE=[(-43,-12),(43,-12),(45,-10),(45,5),(38,12),(-43,12),(-45,10),(-45,-10)]
CORNERS=np.array([[x,y,z] for z in (-6,6) for x,y in OUTLINE],float)
OFFSET,QUAT=WRIST_MOUNTS[DEFAULT_WRIST]
EYE=1000*(np.asarray(OFFSET)-GRASP_CENTER_HAND_M)
CAM=Rotation.from_quat(np.roll(QUAT,-1)).as_matrix()
A=np.arange(72)*2*np.pi/72
DIR=np.stack([np.cos(A),np.sin(A)],1)
POSE=("longitudinal_mm","lateral_mm","depth_mm","yaw_deg","pitch_deg","roll_deg")
CROP=("center_px","skew_px","area_frac","height_px")
# X along the tab, Y across it and Z pointing up, relative to the fingertip.
LOW=np.array([-49,-10,-20,-18,-16,-16.])
HIGH=np.array([49,10,18,18,16,16.])


def project(p):
    rot=Rotation.from_euler("ZYX",p[3:],degrees=True).as_matrix()
    hand=(CORNERS@rot.T+p[:3])*[1,-1,-1]
    q=(hand-EYE)@CAM
    return q[:,:2]/q[:,2:]*(1280*19/36)+[640,480]


def clipped(p,top=328,bottom=960):
    # Clip the convex projection at the housing and image boundaries.
    hull=cv2.convexHull(p.astype(np.float32)).reshape(-1,2).astype(float)
    for y,sign in ((top,1),(bottom,-1)):
        ok=sign*(hull[:,1]-y)>=0
        if ok.all():
            continue
        if not ok.any():
            raise ValueError("Outside field of view")
        a=hull[ok!=np.roll(ok,-1)]
        b=np.roll(hull,-1,axis=0)[ok!=np.roll(ok,-1)]
        cut=a+(b-a)*((y-a[:,1])/(b[:,1]-a[:,1]))[:,None]
        hull=cv2.convexHull(np.vstack([hull[ok],cut]).astype(np.float32)).reshape(-1,2).astype(float)
    return hull


def support(p):
    return (p@DIR.T).max(0)


def points(image,strict=False):
    hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    mask=cv2.inRange(hsv,(13,72,95) if strict else (12,60,85),(19,255,255) if strict else (20,255,255))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours or max(map(cv2.contourArea,contours))<.004*mask.size:
        raise ValueError("No measurable tab")
    c=max(contours,key=cv2.contourArea)
    return cv2.convexHull(c).reshape(-1,2).astype(float)+.5,c


def crop(image,strict=False):
    if image.shape!=(128,128,3):
        raise ValueError("Expected the reader's 128-square crop")
    _,c=points(image,strict)
    mask=cv2.drawContours(np.zeros((128,128),np.uint8),[c],-1,1,-1)
    rows=np.flatnonzero(mask.sum(1)>=8)
    if len(rows)<16:
        raise ValueError("Insufficient visible strip")
    mid=(mask.argmax(1)+127-mask[:,::-1].argmax(1)+1)/2-64
    def section(lo,hi):
        return np.median(mid[rows[int(lo*len(rows)):int(hi*len(rows))]])
    return np.array([section(.25,.75),section(.7,.9)-section(.1,.3),mask.mean(),len(rows)])


def invert(hull):
    observed=support(hull)
    def residual(p):
        return support(clipped(project(p)))-observed
    # A fixed coarse longitudinal search avoids choosing an initial pose by command.
    initial=min(([x,0,-2,0,0,0] for x in range(-42,43,6)),key=lambda p:np.abs(residual(p)).mean())
    res=least_squares(residual,initial,bounds=(LOW,HIGH),loss="soft_l1",f_scale=1.5,
                      jac="3-point",diff_step=2e-4,max_nfev=90)
    # Re-evaluate using explicit physical increments, including at zero angle.
    def jac(p):
        inc=np.eye(6)*.003
        return np.stack([(residual(p+d)-residual(p-d))/.006 for d in inc],1)
    res=least_squares(residual,res.x,jac=jac,bounds=(LOW,HIGH),loss="soft_l1",f_scale=1.5,max_nfev=50)
    p=res.x
    jacobian=jac(p)
    sv=np.linalg.svd(jacobian,compute_uv=False)
    err=float(np.sqrt(np.mean(res.fun**2)))
    edge=bool(hull[:,1].min()<=330 or hull[:,1].max()>=958)
    bound=bool(min((HIGH-p).min(),(p-LOW).min())<.1)
    ok=bool(res.success and not bound and not edge and err<=2 and sv[-1]>.1)
    return p,dict(clipped=edge,bound=bound,rms_px=err,min_singular=float(sv[-1]),valid=ok)
