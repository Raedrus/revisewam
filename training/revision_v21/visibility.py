"""Test a wrist hypothesis against visible workspace evidence.

A gripper can hide part of the tab. Missing points cannot drag the estimate
toward the visible half. The second view may veto the first, never move it.
"""
import numpy as np
from training.revision_v2.sensors import workspace_camera,tip_pose
from .foreground import crop_pair
from .geometry import Unseen
from .stereo import camera_model,shape,silhouette,estimate
from scipy.spatial.transform import Rotation


def diagnostic(wrist,workspace,h,solution):
    if not solution.stable:
        raise Unseen("wrist_unstable")
    _,parts,(tip,rotation)=crop_pair(wrist,workspace,h)
    if not all(x.clear for x in parts):
        raise Unseen("unavailable")
    cam=workspace_camera(1280,960)
    measured=silhouette(parts[1].mask,np.rint(cam.project(tip))-160)
    project=camera_model(cam,tip,rotation@np.diag([1.,-1.,-1.]))
    p=np.array(solution.parameters)
    xyz=shape(p)@Rotation.from_euler("ZYX",p[3:6],degrees=True).as_matrix().T+p[:3]
    residual=project(xyz)-measured
    overlap=float(np.mean(abs(residual)<3.5))
    outside=float(np.quantile(np.maximum(-residual,0),.95))
    # Reuse the held-out workspace projection constraints. Never calibrate on
    # comparison images, downstream outcomes, or evaluation-role examples.
    return dict(overlap=overlap,outside_px=outside,missing_px=float(np.quantile(residual,.95)),
                supported=bool(overlap>=.25 and outside<=4.))


def observed_hold(wrist,workspace,h):
    try:
        first=estimate(wrist,workspace,h,wrist_only=True)
        result=diagnostic(wrist,workspace,h,first)
    except Unseen:
        return None
    if result["supported"]:
        return first
    return None
