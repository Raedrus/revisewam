"""Select the archived bare or level pickup geometry on either existing guide layout. Audit static transforms."""
import math
from unittest.mock import patch
import numpy as np
from training.revision_io_repeat.study import build_runner as original
from training.revision_isolation.collect import geometry
from .protocol import require,write,read


def build_runner(engine,plan,job,out,phase):
    from sim import rack_scene as rack
    from sim.scene import material
    import isaaclab.sim as sim
    from pxr import UsdGeom,Usd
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
