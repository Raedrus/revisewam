"""Precision readback for the last draw's four supported scenes. Never writes simulation attributes."""
import math
from unittest.mock import patch
import numpy as np
from training.revision_io_repeat.study import build_runner as original
from training.revision_isolation.collect import geometry
from .protocol import require, write, read, RUN


def orientation(prim,world_axis,phase,job,name):
    from pxr import UsdGeom,Usd
    q=prim.GetAttribute("xformOp:orient").Get()
    w=float(q.GetReal())
    x,y,z=map(float,q.GetImaginary())
    order=list(prim.GetAttribute("xformOpOrder").Get())
    parent=UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    print("Orientation audit",name,order,[w,x,y,z],world_axis,flush=True)
    require(np.array_equal(np.array(parent),np.eye(4)) and x==y==0 and w>0 and z>0 and
            abs(math.hypot(w,z)-1)<1e-7 and order.count("xformOp:orient")==1 and
            set(order)<= {"xformOp:translate","xformOp:orient","xformOp:scale"}, "Unexpected transform")
    if "xformOp:scale" in order:
        require(min(prim.GetAttribute("xformOp:scale").Get())>0 and
                order.index("xformOp:scale")>order.index("xformOp:orient"),"Unexpected scale")
    theta=2*math.atan2(z,w)
    heading=[math.cos(theta),math.sin(theta),0.]
    theta32=2*math.acos(w)
    from_real=[math.cos(theta32),math.sin(theta32),0.]
    require(np.max(abs(np.subtract(from_real,world_axis)))<1e-10,"Unexplained matrix discrepancy")
    require(abs(theta-math.radians(job["reset_jitter"][2]))<1e-9,"Quaternion does not describe reset")
    folder=RUN/"heading"
    record=dict(order=order,quaternion=[w,x,y,z],world_axis=world_axis,unit_axis=heading,
                from_real=from_real,theta_radians=theta,matrix_radians=theta32)
    if phase=="execute":
        require(record==read(folder/f"capture-{job['scene_id']}-{name}.json"),"Changed rotation readback")
    write(folder/f"{phase}-{job['scene_id']}-{name}.json",record)
    return heading


def build_runner(engine,plan,job,out,phase):
    from sim import rack_scene as rack
    from sim.scene import material
    import isaaclab.sim as sim
    from pxr import UsdGeom,Usd
    require(job["reset"] in range(212,216) and job["reset_jitter"]==[.5392,-2.3498,.029],"Precision check scope")
    gap=job["stop_gap_mm"]
    g=geometry(job["reset_jitter"],dict(mode=job["support"],gap=gap or 0.))
    pads=["support","rear"] if job["support"]=="flat2" else []
    old=rack.RackScene._spawn_fixture
    def spawn(scene):
        old(scene)
        for k in pads:
            pad=sim.CuboidCfg(size=(.016,.040,.003),visual_material=material((.36,.24,.57)),
                collision_props=sim.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.))
            pad.func("/World/Pad_"+k,pad,translation=tuple(map(float,g[k])),
                     orientation=(math.cos(g["yaw"]/2),0.,0.,math.sin(g["yaw"]/2)))
    with patch.object(rack.RackScene,"_spawn_fixture",spawn):
        runner=original(engine,plan,job,out,phase)
    runner.xyz=np.asarray(g["tab"])
    stage=runner.scene.sim.get_initial_stage()
    records={}
    require(stage.GetPrimAtPath("/World/PickupStop").IsValid()==(gap is not None),"Stop presence")
    for k in ("support","rear"):
        require(stage.GetPrimAtPath("/World/Pad_"+k).IsValid()==(k in pads),"Support presence")
    for k in (["stop",*pads] if gap is not None else []):
        name="/World/PickupStop" if k=="stop" else "/World/Pad_"+k
        prim=stage.GetPrimAtPath(name)
        tr=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        xyz=list(tr.ExtractTranslation())
        axis=list(tr.TransformDir((1.,0.,0.)))
        print("Setup axis",k,axis,g["yaw"],flush=True)
        axis=(np.asarray(axis) / np.linalg.norm(axis)).tolist()
        axis=orientation(prim,axis,phase,job,k)
        require(np.max(np.abs(np.subtract(xyz,g[k])))<1e-6,"Setup translation")
        require(np.max(np.abs(np.subtract(axis,[math.cos(g["yaw"]),math.sin(g["yaw"]),0])))<1e-4,
                f"Setup heading {k} {axis} vs {g}")
        if k!="stop":
            require(np.max(np.abs(np.subtract(axis,records["stop"]["axis"])))<1e-6,"Pad-stop heading")
        records[k]=dict(xyz=xyz,axis=axis)
    folder=out/"audit/support"
    if phase=="execute":
        require(records==read(folder/("capture-"+job["scene_id"]+".json")),"Support moved")
    write(folder/(phase+"-"+job["scene_id"]+".json"),records)
    return runner
