"""Sensor-only PLACE demonstration generator. Restricted to demo_fit."""
import numpy as np
from scipy.spatial.transform import Rotation
from training.revision_v2.contracts import DEST,check
from training.revision_v2.sensors import (TOP_DOWN,TIP_OFFSET,Q_MIN,Q_MAX,
                                         tip_pose,hand_kinematics,finger_gap_m)

ARMS=('yaw','level')


def align(parameters,arm):
    """Align a rigid estimate from the arrival images with the public task frame."""
    p=np.asarray(parameters,dtype=np.float64)
    check(arm in ARMS and p.shape==(8,) and np.isfinite(p).all() and
          np.max(abs(p[3:6]))<24.8,'Invalid hand measurement')
    angles=p[3:6] if arm=='level' else [p[3],0.,0.]
    axes=Rotation.from_euler('z',DEST[2]).as_matrix() @ Rotation.from_euler(
        'ZYX',angles,degrees=True).as_matrix().T
    xy=np.asarray(DEST[:2])-(axes@p[:3])[:2]*.001
    return np.r_[xy,.055],axes@TOP_DOWN


def step_toward(q,tip,rotation,jaw):
    pos,R,J=hand_kinematics(q)
    err=np.r_[tip-rotation@TIP_OFFSET-pos,Rotation.from_matrix(rotation@R.T).as_rotvec()]
    dq=J.T@np.linalg.solve(J@J.T+.03**2*np.eye(6),err)
    scale=min(1.,.045/max(np.max(abs(dq)),1.e-8))
    return np.r_[np.clip(q[:7]+dq*scale,Q_MIN,Q_MAX),jaw,jaw].astype(np.float32)


def execute(observe,write,parameters,arm):
    """Never consumes setup, grasp intent, verdicts, elapsed episode time or object state."""
    end,R=align(parameters,arm)
    start,A,_=tip_pose(observe()[2])
    change=Rotation.from_matrix(R@A.T).as_rotvec()
    # Align above the station, then descend vertically with the measured hand transform.
    for i in range(30):
        t=(i+1)/30
        t=t*t*(3-2*t)
        point=start*(1-t)+np.r_[end[:2],start[2]]*t
        write(step_toward(observe()[2],point,Rotation.from_rotvec(change*t).as_matrix()@A,.002))
    last=None
    stable=0
    for _ in range(100):
        q=observe()[2]
        tip,B,_=tip_pose(q)
        error=np.linalg.norm(tip[:2]-end[:2])
        tilt=Rotation.from_matrix(B@R.T).magnitude()
        settled=(last is not None and np.linalg.norm(tip-last)<.0002 and error<=.0015
                 and abs(tip[2]-end[2])<=.0015 and tilt<.018 and .016<=finger_gap_m(q)<.035)
        stable=stable+1 if settled else 0
        if stable>=6:break
        last=tip
        approach=np.r_[end[:2],max(end[2],tip[2]-.004)]
        write(step_toward(q,approach,R,.002))
    q=observe()[2]
    low,B,_=tip_pose(q)
    released=stable>=6
    point,orient,jaw=(end,R,.040) if released else (low,B,.002)
    for _ in range(22):
        write(step_toward(observe()[2],point,orient,jaw))
    for _ in range(95):
        q=observe()[2]
        pos=tip_pose(q)[0]
        if pos[2]>=.110:break
        write(step_toward(q,np.r_[point[:2],min(.115,pos[2]+.006)],orient,jaw))
    return dict(released=released,stalled=not released,min_tip_z_m=low[2],
                xy_deflect_m=np.linalg.norm(low[:2]-end[:2]))
