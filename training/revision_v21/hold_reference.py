"""Independent measurement for handoff studies only.

The access boundary is stricter than a simulator oracle. This code sees three
ordinary exposures and a joint sample. It never reads an object transform, CAD
mesh, contact, reset key, commanded offset, support setting or outcome. Fit the
wrist and oblique outlines. Check the third, held-out workspace projection.
The oblique view is denied to the actor and deployable handoff estimator.
"""
import numpy as np
import cv2
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from training.revision_v2.sensors import PinholeCam, tip_pose, workspace_camera, wrist_camera
from training.revision_v2.contracts import array
from .geometry import Unseen, unit

ANGLES=np.arange(72)*2*np.pi/72
DIRECTIONS=np.column_stack([np.cos(ANGLES),np.sin(ANGLES)])


def oblique_camera():
    # Fixed calibrated external camera, shared with the old video diagnostic.
    eye=np.array([.125,.390,.195])
    f=unit(np.array([.340,.115,.026])-eye)
    r=unit(np.cross(f,[0,0,1]))
    return PinholeCam(eye,np.stack([r,np.cross(f,r),f],1),
                      workspace_camera(1280,960).K.copy(),1280,960)


def visible_hull(rgb):
    array(rgb,(960,1280,3),np.uint8)
    mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),(11,60,76),(20,255,255))
    cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        raise Unseen("no_visible_region")
    c=max(cs,key=cv2.contourArea)
    x,y,w,h=cv2.boundingRect(c)
    if cv2.contourArea(c)<350 or min(x,y)<=1 or x+w>=1279 or y+h>=959:
        raise Unseen("low_visibility")
    return cv2.convexHull(c).reshape(-1,2).astype(float)+.5


def vertices(p):
    # Only nominal 90 x 24 x 12 mm scale. Bevel lengths are unknown nuisance
    # parameters fitted from the image boundaries, not imported from the scene.
    a,b=p[6:8]
    corners=np.array([[-45+a,-12],[45-a,-12],[45,-12+a],[45,12-b],
                      [45-b,12],[-45+a,12],[-45,12-a],[-45,-12+a]])
    return np.column_stack([np.tile(corners,(2,1)),np.repeat([-6.,6.],8)])


def project(points,cam):
    pts=(points-cam.eye)@cam.R
    if np.any(pts[:,2]<=0):
        raise Unseen("behind_camera")
    uvw=pts@cam.K.T
    return uvw[:,:2]/uvw[:,2:]


def outline(uv):
    return (uv@DIRECTIONS.T).max(0)


def reference(workspace,wrist,comparison,q):
    array(q,(9,))
    ws=workspace_camera(1280,960)
    wr=wrist_camera(ws,q)
    aux=oblique_camera()
    tip,rot,_=tip_pose(q)
    basis=rot@np.diag([1.,-1.,-1.])
    actual=[visible_hull(view) for view in (wrist,comparison,workspace)]
    obs=[outline(h) for h in actual]
    if np.min(actual[0][:,1])<333:
        raise Unseen("housing_clip")
    if np.linalg.norm(np.cross(unit(tip-wr.eye),unit(tip-aux.eye)))<.18:
        raise Unseen("degenerate_parallax")

    def world(p):
        R=Rotation.from_euler("ZYX",p[3:6],degrees=True).as_matrix()
        return tip+(vertices(p)@R.T+p[:3])@basis.T*.001

    def residual(p):
        xyz=world(p)
        # The external view can be partly occluded by a finger. Points outside
        # the projected convex boundary are always contradictory, whereas
        # missing foreground can be due to occlusion.
        wr_d=outline(project(xyz,wr))-obs[0]
        ext=outline(project(xyz,aux))-obs[1]
        return np.r_[wr_d, np.where(ext<0,ext,ext*.65)]

    start=min(([offset,0,-6.,0,0,0,3,5] for offset in range(-45,46,5)),
              key=lambda p:np.median(abs(residual(p))))
    lo=np.array([-55,-15,-24,-25,-25,-25,.1,.2])
    hi=np.array([55,15,18,25,25,25,6,11])
    fit=least_squares(residual,start,bounds=(lo,hi),loss="soft_l1",f_scale=1.5,
                      x_scale="jac",max_nfev=70)
    p=fit.x
    if not fit.success or min(np.min(p[:6]-lo[:6]),np.min(hi[:6]-p[:6]))<.2:
        raise Unseen("out_of_fit")
    residuals=[outline(project(world(p),cam))-s for cam,s in zip((wr,aux,ws),obs)]
    # External foreground often lacks its rear edge. Test symmetric agreement
    # at the visible boundary and ensure visible pixels stay inside projection.
    overlap=[float(np.mean(abs(r)<3.5)) for r in residuals]
    outside=[float(np.quantile(np.maximum(-r,0),.95)) for r in residuals]
    if min(overlap[0]/.78,overlap[1]/.32,overlap[2]/.25)<1 or max(outside)>4.:
        raise Unseen("held_out_projection")
    jac=np.stack([(residual(p+d)-residual(p-d))/.02 for d in np.eye(8)*.01],1)
    observed=np.abs(np.r_[residuals[0],residuals[1]])<3.5
    s=np.linalg.svd(jac[observed],compute_uv=False)
    if s[-1]<.12:
        raise Unseen("ill_conditioned")
    # Local sensitivity to two pixels of perturbation, not calibrated confidence.
    sens=2*np.sqrt(np.diag(np.linalg.inv(jac[observed].T@jac[observed])))[:3]
    if np.max(sens)>2.:
        raise Unseen("unstable_depth")
    rotation=Rotation.from_euler("ZYX",p[3:6],degrees=True).as_matrix()
    return dict(centre_mm=p[:3].tolist(),axis=rotation[:,0].tolist(),overlap=overlap,
                outside_px=outside,sensitivity_mm=sens.tolist(),condition=float(s[0]/s[-1]))
