"""Censored perspective projection of an externally visible convex object.
Only the observed wrist/workspace images and a 5x9 encoder packet are inputs.
The upper silhouette is censored in every fit, even on originally clear views.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from training.revision_v2.contracts import array
from training.revision_v2.sensors import tip_pose,workspace_camera,wrist_camera
from training.revision_v21.foreground import crop_pair
from training.revision_v21.geometry import Unseen
from training.revision_v21.stereo import LOWER,UPPER,shape,span,silhouette,camera_model

I=np.r_[np.arange(16),np.arange(8)]
J=np.r_[np.roll(np.arange(8),-1),np.roll(np.arange(8,16),-1),np.arange(8,16)]

def clip_support(uv,bound):
    # Projected edges are straight in an undistorted pinhole image. Clip those
    # edges, never move an invisible vertex to an apparent object endpoint.
    signs=uv[:,1]>=bound
    if not signs.any():
        raise Unseen('outside_visible_halfplane')
    use=signs[I]!=signs[J]
    a,b=uv[I[use]],uv[J[use]]
    t=(bound-a[:,1])/(b[:,1]-a[:,1])
    return span(np.concatenate((uv[signs],a+(b-a)*t[:,None])))

def fit(w,s,h,censor=True):
    array(h,(5,9))
    _,parts,(tip,rotation)=crop_pair(w,s,h)
    wr,ws=parts
    if not ws.clear or wr.state not in ('clear','housing'):
        raise Unseen('unreliable_foreground')
    cutoff=float(np.where(wr.mask)[0].min()+176)
    a=silhouette(wr.mask,np.array([288,176]))
    cam=workspace_camera(1280,960)
    wrist=wrist_camera(cam,h[-1])
    axes=rotation@np.diag([1.,-1.,-1.])
    projection=wrist.K@wrist.R.T
    W=projection@axes*.001
    c=projection@(tip-wrist.eye)
    b=silhouette(ws.mask,np.rint(cam.project(tip))-160)
    workspace=camera_model(cam,tip,axes)
    def discrepancy(p):
        xyz=shape(p)@Rotation.from_euler('ZYX',p[3:6],degrees=True).as_matrix().T+p[:3]
        u=xyz@W.T+c
        if u[:,2].min()<=0:
            raise Unseen('behind_camera')
        uv=u[:,:2]/u[:,2:]
        outline=clip_support(uv,cutoff) if censor else span(uv)
        return outline-a,workspace(xyz)-b
    def residual(p):
        wrist_error,external=discrepancy(p)
        # Every segmented point must project inside the shape. The workspace
        # silhouette can be an arbitrary subset. Never reward shrinking to it.
        return np.r_[wrist_error,np.minimum(external,0.)]
    starts=[]
    for pitch in (-14.,0.,14.):
        seeds=[np.array([dx,0,-6,0,pitch,0,3.,5.]) for dx in range(-45,46,5)]
        starts.append(min(seeds,key=lambda p:np.median(abs(residual(p)))))
    fits=[]
    for start in starts:
        try:
            z=least_squares(residual,start,bounds=(LOWER,UPPER),loss='soft_l1',
                            f_scale=1.5,x_scale='jac',max_nfev=70)
            if z.success and np.isfinite(z.x).all():
                fits.append(z)
        except Unseen:
            continue
    if len(fits)<2:raise Unseen('no_consensus')
    z=min(fits,key=lambda a:a.cost)
    p=z.x
    if min(np.min(p[:6]-LOWER[:6]),np.min(UPPER[:6]-p[:6]))<=.2:
        raise Unseen('fit_boundary')
    ew,es=discrepancy(p)
    visible=np.abs(ew)<3.5
    coverage=[float(visible.mean()),float(np.mean(abs(es)<3.5))]
    outside=[float(np.quantile(np.maximum(-r,0.),.95)) for r in (ew,es)]
    if coverage[0]<.78 or coverage[1]<.25 or max(outside)>4.:
        raise Unseen('projection')
    # Discard missing directions. Marginalize rotation and uncertain trim
    # directions instead of assuming that a hidden corner is known.
    jac=np.stack([(discrepancy(p+d)[0]-discrepancy(p-d)[0])/.02 for d in np.eye(8)*.01],axis=1)[visible]
    j=jac[:,:3]-jac[:,3:]@np.linalg.lstsq(jac[:,3:],jac[:,:3],rcond=1.e-7)[0]
    if np.linalg.svd(j,compute_uv=False)[-1]<.12:
        raise Unseen('unobservable_translation')
    sensitivity=2*np.sqrt(np.diag(np.linalg.inv(j.T@j)))
    if not np.isfinite(sensitivity).all() or max(sensitivity)>2.:
        raise Unseen('depth_uncertain')
    alternatives=[f for f in fits if f.cost<=z.cost+len(ew)*.5]
    spread=max(float(np.linalg.norm(f.x[:3]-p[:3])) for f in alternatives)
    if spread>2.:raise Unseen('ambiguous')
    return dict(parameters=p.tolist(),center=p[:3].tolist(),sensitivity=sensitivity.tolist(),
                spread=spread,coverage=coverage,outside=outside,cutoff=cutoff)

def estimate(w,s,h,censor=True):
    try:
        return dict(reason='measured',**fit(w,s,h,censor=censor))
    except (Unseen,np.linalg.LinAlgError,FloatingPointError) as e:
        return dict(reason=str(e))
