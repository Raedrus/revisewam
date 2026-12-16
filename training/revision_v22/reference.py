"""Assessment only. Blind oblique + wrist optical reference with held-out workspace checks.

No use of deployment fits, commanded displacement, condition, true geometry or scores.
A clipped wrist edge imposes an inequality. Oblique rays must constrain the hidden end.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from training.revision_v2.sensors import tip_pose, workspace_camera, wrist_camera
from training.revision_v21.geometry import Unseen, unit
from training.revision_v21.hold_reference import (
    DIRECTIONS, visible_hull, outline, oblique_camera, vertices, project, reference)


def fit_clipped(workspace,wrist,comparison,q):
    tip,rot,_=tip_pose(q)
    axes=rot@np.diag([1.,-1.,-1.])
    ws=workspace_camera(1280,960)
    cam=(wrist_camera(ws,q),oblique_camera(),ws)
    if np.linalg.norm(np.cross(unit(tip-cam[0].eye),unit(tip-cam[1].eye)))<.18:
        raise Unseen('low_parallax')
    hulls=[visible_hull(img) for img in (wrist,comparison,workspace)]
    supports=np.stack([outline(h) for h in hulls])
    p=hulls[0]
    top=p[:,1].min()
    # A wrist support with its active vertex on the housing is only a lower bound.
    active=p[(p@DIRECTIONS.T).argmax(0)]
    usable=active[:,1]>top+3.
    if top>=333 or usable.sum()<20:
        raise Unseen('not_enough_visible_edges')
    lo=np.array([-55,-15,-24,-25,-25,-25,.1,.2])
    hi=np.array([55,15,18,25,25,25,6,11])
    def errors(x,views=2):
        Q=Rotation.from_euler('ZYX',x[3:6],degrees=True).as_matrix()
        world=tip+(vertices(x)@Q.T+x[:3])@axes.T*.001
        return np.stack([outline(project(world,c))-supports[i] for i,c in enumerate(cam[:views])])
    def residual(x):
        w,o=errors(x)
        return np.r_[np.where(usable,w,w.clip(max=0)), np.where(o<0,o,.65*o)]
    fits=[]
    for tilt in (-12.,0.,12.):
        X=[np.array([d,0.,-6.,0.,tilt,0.,3.,5.]) for d in range(-45,46,5)]
        start=min(X,key=lambda x: np.mean(np.abs(residual(x))))
        solve=least_squares(residual,start,bounds=(lo,hi),loss='soft_l1',f_scale=1.5,
                            x_scale='jac',max_nfev=90)
        if solve.success and np.isfinite(solve.x).all():
            fits.append(solve)
    if len(fits)<2:
        raise Unseen('no_solution')
    best=min(fits,key=lambda v:v.cost)
    x=best.x
    if min(np.min(x[:6]-lo[:6]),np.min(hi[:6]-x[:6]))<.2:
        raise Unseen('limit')
    w,o,s=errors(x,3)
    cover=np.array([np.mean(abs(v)<3.5) for v in (w[usable],o,s)])
    outside=np.array([np.quantile((-v).clip(min=0),.95) for v in (w,o,s)])
    if np.any(cover<np.array([.78,.32,.25])) or max(outside)>4:
        raise Unseen('projection')
    # Require the oblique camera to see the distal cap, not just the finger side.
    Q=Rotation.from_euler('ZYX',x[3:6],degrees=True).as_matrix()
    xyz=vertices(x)
    uv=project(tip+(xyz@Q.T+x[:3])@axes.T*.001,cam[1])
    # Distal = vertices adjacent to the edge censored in the wrist.
    wrist_uv=project(tip+(xyz@Q.T+x[:3])@axes.T*.001,cam[0])
    sign=np.sign(xyz[wrist_uv[:,1].argmin(),0])
    distal=xyz[(uv@DIRECTIONS.T).argmax(0),0]*sign>30
    if np.sum(distal & (abs(o)<3.5))<6:
        raise Unseen('no_distal_support')
    # Marginalize orientation and bevel nuisances using only unoccluded rays.
    good=np.r_[usable & (abs(w)<3.5),abs(o)<3.5]
    jac=np.stack([((errors(x+d)-errors(x-d))/.02).ravel()
                  for d in np.eye(8)*.01],1)[good]
    reduced=jac[:,:3]-jac[:,3:]@np.linalg.lstsq(jac[:,3:],jac[:,:3],rcond=1.e-7)[0]
    if np.linalg.svd(reduced,compute_uv=False)[-1]<.12:
        raise Unseen('unresolved')
    sens=2*np.sqrt(np.diag(np.linalg.inv(reduced.T@reduced)))
    spread=max(np.linalg.norm(x[:3]-f.x[:3]) for f in fits if f.cost<best.cost+36.)
    if spread>2 or max(sens)>2:
        raise Unseen('unstable')
    return dict(centre_mm=x[:3].tolist(),axis=Q[:,0].tolist(),overlap=cover.tolist(),
                outside_px=outside.tolist(),sensitivity_mm=sens.tolist(),spread=float(spread),
                distal=int(sum(distal & (abs(o)<3.5))))


def optical(workspace,wrist,comparison,q):
    try:
        clipped=visible_hull(wrist)[:,1].min()<333
        fn=fit_clipped if clipped else reference
        return dict(kind='clipped' if clipped else 'full',**fn(workspace,wrist,comparison,q))
    except (Unseen,np.linalg.LinAlgError,FloatingPointError) as error:
        return dict(reason=str(error))
