"""A fit-set diagnostic on in-hand observability from the two ordinary cameras.

No exposure to the comparison camera, role, action, fixture ID or simulator
state. Public dimensions, estimated corner trims and calibrated joint FK.
"""
from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from training.revision_v2.contracts import array,check
from training.revision_v2.sensors import workspace_camera,wrist_camera,tip_pose
from .foreground import crop_pair
from .geometry import Unseen

ANGLES=np.arange(96)*np.pi/48
NORMALS=np.stack((np.cos(ANGLES),np.sin(ANGLES)))
LOWER=np.array([-55.,-15,-24,-25,-25,-25,.1,.2])
UPPER=np.array([55.,15,18,25,25,25,6,11])


def shape(x):
    # Chamfered 90 x 24 x 12 mm tab. Two trim dimensions are estimated anew.
    a,b=x[-2:]
    poly=np.array([[-45+a,-12],[45-a,-12],[45,-12+a],[45,12-b],
                   [45-b,12],[-45+a,12],[-45,12-a],[-45,-12+a]])
    return np.column_stack((np.tile(poly,(2,1)),np.repeat([-6.,6.],8)))


def space(q,x):
    tip,rot,_=tip_pose(q)
    hand=rot@np.diag([1.,-1.,-1.])
    axis=Rotation.from_euler("ZYX",x[3:6],degrees=True).as_matrix()
    return tip+((shape(x)@axis.T+x[:3])@hand.T)*.001


def span(uv):
    return np.max(uv@NORMALS,0)


def camera_model(cam,tip,axes):
    # Embedded world-to-camera matrix in hand coordinates, input mm.
    projection=cam.K@cam.R.T
    mat=projection@axes*.001
    off=projection@(tip-cam.eye)
    def evaluate(xyz):
        xyz_cam=xyz@mat.T+off
        if np.min(xyz_cam[:,2])<=0:
            raise Unseen("outside_camera")
        return span(xyz_cam[:,:2]/xyz_cam[:,2:])
    return evaluate


def silhouette(mask,offset):
    edges,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not edges:
        raise Unseen("empty")
    contour=cv2.convexHull(max(edges,key=cv2.contourArea)).reshape(-1,2)
    return span(contour.astype(float)+np.asarray(offset)+.5)


@dataclass(frozen=True, slots=True)
class Estimate:
    parameters: list
    errors: list
    inward: list
    support: list
    uncertainty_mm: list
    stable: bool


def estimate(wrist,workspace,history,*,wrist_only=False):
    array(history,(5,9))
    q=history[-1]
    _,parts,(tip,rotation)=crop_pair(wrist,workspace,history)
    ws=workspace_camera(1280,960)
    wr=wrist_camera(ws,q)
    records=[(wr,parts[0],[288,176])]
    if not wrist_only:
        records.append((ws,parts[1],np.rint(ws.project(tip))-160))
    functions=[]
    axes=rotation@np.diag([1.,-1.,-1.])
    for cam,part,offset in records:
        if not part.clear:
            raise Unseen(part.state)
        functions.append((camera_model(cam,tip,axes),silhouette(part.mask,offset)))
    def discrepancy(x):
        xyz=shape(x)@Rotation.from_euler("ZYX",x[3:6],degrees=True).as_matrix().T+x[:3]
        return [render(xyz)-measurement for render,measurement in functions]
    def residual(x):
        # Occlusion can hide the back side in the workspace image. A predicted
        # edge falling inside a visible point remains a full discrepancy.
        err=discrepancy(x)
        if len(err)==2:
            err[1]=np.where(err[1]<0,err[1],.55*err[1])
        return np.concatenate(err)
    initial=min((np.array([dx,0,-6.,0.,0.,0.,3.,5.]) for dx in range(-45,46,5)),
                key=lambda x:np.median(abs(residual(x))))
    fit=least_squares(residual,initial,bounds=(LOWER,UPPER),loss="soft_l1",f_scale=1.5,
                      x_scale="jac",max_nfev=70)
    p=fit.x
    err=discrepancy(p)
    support=[float(np.mean(abs(e)<3.5)) for e in err]
    inward=[float(np.quantile(np.maximum(-e,0.),.95)) for e in err]
    visible=abs(np.concatenate(err))<3.5
    jac=np.stack([(residual(p+d)-residual(p-d))/.02 for d in np.eye(8)*.01],axis=1)[visible]
    s=np.linalg.svd(jac,compute_uv=False)
    sensitivity=[]
    if len(s)==8 and s[-1]>.12:
        sensitivity=(2*np.sqrt(np.diag(np.linalg.inv(jac.T@jac))[:3])).tolist()
    stable=bool(sensitivity and fit.success and
           min(np.min(p[:6]-LOWER[:6]),np.min(UPPER[:6]-p[:6]))>.2 and
           max(sensitivity)<=2 and max(inward)<=4 and support[0]>=.78 and min(support)>=.25)
    return Estimate(p.tolist(),[float(np.median(abs(x))) for x in err],inward,support,sensitivity,stable)
