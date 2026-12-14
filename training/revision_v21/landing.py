"""Post-execution diagnosis from wrist, oblique and workspace pixels and encoders.

No physical verdict, privileged object pose, inspector model, setup setting,
or privileged-time signal is needed. These quantities never drive an action.
"""
from statistics import median
import sys
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from training.revision_v2.contracts import DEST, check, digest, load
from training.revision_v2.replay import camera, unpack
from training.revision_v2.sensors import workspace_camera, tip_pose
from .contracts import HERE, REPORT, OUT, once
from .events import reduce_events
from .geometry import Unseen
from .hold_reference import oblique_camera, vertices, project, outline
from .inspector_rgb import BOXES
from .stereo import estimate

BASE=np.asarray(DEST,float)*1000.
CAMS=(oblique_camera(),workspace_camera(1280,960))
LIMITS=([-70,-50,-10,-40,-40,-40,.1,.2],[70,50,65,40,40,40,6,11])


def observed(rgb,box):
    y0,y1,x0,x1=box
    check(rgb.shape==(960,1280,3) and rgb.dtype==np.uint8,"RGB only")
    c=rgb[y0:y1,x0:x1]
    mask=cv2.inRange(cv2.cvtColor(c,cv2.COLOR_RGB2HSV),(8,58,45),(20,255,255))
    cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not cs or max(map(cv2.contourArea,cs))<350:
        raise Unseen("no silhouette")
    c=max(cs,key=cv2.contourArea)
    x,y,w,h=cv2.boundingRect(c)
    if min(x,y,x1-x0-x-w,y1-y0-y-h)<2:
        raise Unseen("partial silhouette")
    return outline(cv2.convexHull(c).reshape(-1,2).astype(float)+[x0+.5,y0+.5])


def polygon(p):
    rot=Rotation.from_euler("ZYX",p[3:6],degrees=True).as_matrix()
    return vertices(p)@rot.T+p[:3]+BASE


def recover(obs):
    def residual(x):
        points=polygon(x)/1000.
        return np.stack([outline(project(points,c))-o for c,o in zip(CAMS,obs,strict=True)])
    def cost(x):
        e=residual(x)
        # A rail can conceal the edge of a seated tab. Every visible pixel
        # still needs to lie inside its projected support.
        return np.where(e>0,e*.65,e).ravel()
    seeds=[[0.,0.,z,0.,p,0.,3.,5.] for z in (10.,20.) for p in (-9.,0.,9.)]
    result=min((least_squares(cost,x,bounds=LIMITS,loss="soft_l1",f_scale=1.4,x_scale="jac",
                              max_nfev=80) for x in seeds),key=lambda x:x.cost)
    p=result.x
    residuals=residual(p)
    support=np.mean(abs(residuals)<3.5,axis=1)
    outside=np.quantile(np.maximum(-residuals,0.),.95,axis=1)
    if not result.success or min(support)<.4 or max(outside)>4:
        raise Unseen("inconsistent projection")
    jac=result.jac
    if np.linalg.svd(jac,compute_uv=False)[-1]<.05:
        raise Unseen("poor conditioning")
    bottom=polygon(p)[:8,2]
    return dict(x_mm=float(p[0]),y_mm=float(p[1]),z_mm=float(p[2]),
         yaw_deg=float(p[3]),pitch_deg=float(p[4]),roll_deg=float(p[5]),
         bottom_min_mm=float(bottom.min()),bottom_max_mm=float(bottom.max()),
         spread_mm=float(np.ptp(bottom)),projection_support=support.tolist(),
         exterior_px=outside.tolist())


def settled(near,top):
    try:
        return recover([observed(rgb,box) for rgb,box in zip((near,top),BOXES,strict=True)])
    except Unseen as e:
        return dict(unknown=str(e))


def held(params,q):
    tip,R,_=tip_pose(q)
    basis=R@np.diag([1.,-1.,-1.])
    local=Rotation.from_euler("ZYX",params[3:6],degrees=True).as_matrix()
    center=1000.*tip+basis@params[:3]-BASE
    world=basis@local
    bottom=(vertices(params)[:8]@world.T+center)[:,2]
    return dict(x_mm=float(center[0]),y_mm=float(center[1]),z_mm=float(center[2]),
        tip_z_mm=float(1000.*tip[2]),pitch_deg=float(np.degrees(np.arcsin(-world[2,0]))),
        bottom_min_mm=float(bottom.min()),spread_mm=float(np.ptp(bottom)))


def read(f):
    m=unpack(f/"motion.npz")
    info=load(f/"outcome.json")
    b=info["boundaries"]
    row={}
    if "arrival" not in b:
        return row
    t=b["arrival"]
    q=m["q"]
    im=camera(f/"arrival-wrist.png")
    try:
        fit=estimate(im,np.zeros_like(im),q[t-4:t+1],wrist_only=True)
        if fit.stable:
            p=np.array(fit.parameters)
            row["arrival"]=held(p,q[t])
            ev=reduce_events(m,info)
            if ev.D.value is True:
                row["at_request_rigid_proxy"]=held(p,q[ev.D.tick])
                row["request_after_entry_ticks"]=ev.D.tick-t
    except Unseen:
        pass
    if "settled" in b:
        row["end"]=settled(camera(f/"settled-comparison.png"),camera(f/"settled-workspace.png"))
    return row


def fit_reference():
    # Historical fit-only blind visual calls anchor the camera coordinate
    # height. No evaluator-labelled record enters this reference.
    folder=OUT/"review"
    src=folder/"judge_fit/consensus.json"
    ids={r["slot"] for r in load(REPORT/"review-assignments.json")["rows"] if r["role"]=="judge_fit"}
    entries=load(src)["rows"]
    check(len(entries)==len(ids)==48 and ids=={r["id"] for r in entries},"Reference role")
    items=[]
    for r in entries:
        if r["consensus"]!="s":
            continue
        f=folder/"pairs"/r["id"]
        check(digest(f/"seal.json")==r["seal"],"Different reference packet")
        end=settled(camera(f/"settled-comparison.png"),camera(f/"settled-workspace.png"))
        items.append(dict(slot=r["id"],end=end))
    supported=[v["end"] for v in items if "unknown" not in v["end"]]
    check(len(supported)>=3,"No optical reference")
    return dict(visual=digest(src),rows=items,median={k:median(r[k] for r in supported)
        for k in ("x_mm","y_mm","z_mm","pitch_deg","spread_mm","bottom_min_mm","bottom_max_mm")})


def run():
    reference=fit_reference()
    print("Optical alignment reference",len(reference["rows"]),reference["median"],flush=True)
    roster=REPORT/"carry-assignments.json"
    data=[]
    for r in load(roster)["rows"]:
        if r["role"]!="carry_comparison":
            continue
        f=OUT/"slots"/r["slot"]
        seal=load(f/"seal.json")
        for k in ("motion.npz","outcome.json","arrival-wrist.png","settled-comparison.png","settled-workspace.png"):
            if k in seal:
                check(digest(f/k)==seal[k],"Changed sensor file")
        data.append(dict(slot=r["slot"],seal=digest(f/"seal.json"),**read(f)))
    check(len(data)==72,"Incomplete comparison")
    once(REPORT/"landing-optics.json",dict(source=digest(HERE/"landing.py"),assignment=digest(roster),
          reference=reference,rows=data,
          scope="Sensor-only description. Held geometry at request assumes no hand slip. No label or training."))
    print("Landing observations closed",len(data))


if __name__=="__main__":
    cv2.setNumThreads(1)
    if sys.argv[1]=="reference":
        print(fit_reference()["median"])
    elif sys.argv[1]=="read":
        run()
