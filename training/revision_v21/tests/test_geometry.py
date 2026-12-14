import numpy as np
import cv2
import pytest
from scipy.spatial.transform import Rotation
from training.revision_v2.sensors import tip_pose,workspace_camera,wrist_camera
from training.revision_v21.hold_reference import oblique_camera,vertices,project,reference,Unseen
from training.revision_v21.roles import schedule,ROLES
from training.revision_v21.contracts import OUT


def draw(cam,xyz):
    x=np.zeros((960,1280,3),np.uint8)
    pts=np.floor(project(xyz,cam)).astype(np.int32)
    cv2.fillConvexPoly(x,cv2.convexHull(pts),(225,148,62))
    return x


def test_three_view_reference():
    # Analytic projection test with deliberately nonzero pitch and bevel.
    r=next(r for r in schedule(ROLES[0]) if r["goal"]==[0,13])
    with np.load(OUT/"slots"/r["slot"]/"motion.npz") as m:
        q=m["q"][np.flatnonzero(m["stage"]==2)[0]]
    tip,rot,_=tip_pose(q)
    ws=workspace_camera(1280,960)
    views=[ws,wrist_camera(ws,q),oblique_camera()]
    for x in (-8.,0.,7.):
        p=np.array([x,1.,-7.,1.7,-2.3,.6,2.7,6.3])
        points=tip+((vertices(p)@Rotation.from_euler("ZYX",p[3:6],degrees=True).as_matrix().T+p[:3])*
                    np.array([1,-1,-1]))@rot.T*.001
        imgs=[draw(c,points) for c in views]
        result=reference(*imgs,q)
        assert np.linalg.norm(np.array(result["centre_mm"])-p[:3])<1.5
        with pytest.raises(Unseen):
            reference(np.roll(imgs[0],75,axis=0),imgs[1],imgs[2],q)
        with pytest.raises(Unseen):
            reference(imgs[0],np.zeros_like(imgs[1]),imgs[2],q)
