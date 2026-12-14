"""A dedicated inspector environment. A low, dark, rigid shim has a rendered surface.

No access to this module from a reviewer, actor, forecaster or selector.
"""
from unittest.mock import patch
import numpy as np


def spawn(scene):
    from isaaclab.assets import RigidObject,RigidObjectCfg
    import isaaclab.sim as sims
    from pxr import UsdGeom,Gf
    from sim.scene import material
    size=(.040,.012,.005)
    pos=(.340,.115,.005)
    scene.shim=RigidObject(RigidObjectCfg(prim_path="/World/InspectorSupport",
        spawn=sims.CuboidCfg(size=size,visible=False,
            rigid_props=sims.RigidBodyPropertiesCfg(kinematic_enabled=True,disable_gravity=True),
            collision_props=sims.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
            mass_props=sims.MassPropertiesCfg(mass=.1)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos)))
    path="/World/InspectorSurface"
    scene.surface=UsdGeom.Xform.Define(scene.sim.get_initial_stage(),path).AddTranslateOp()
    scene.surface.Set(Gf.Vec3d(*pos))
    display=sims.CuboidCfg(size=size,visual_material=material((.095,.15,.19)))
    display.func(path+"/Shape",display)


def make(layout):
    from sim.revisewam_v2 import preparation
    original=preparation.add_parts
    def add(scene):
        original(scene)
        spawn(scene)
    with patch.object(preparation,"add_parts",add):
        return preparation.make(layout)


def prepare(env,row):
    from pxr import Gf
    import torch
    h=float(row["shim_mm"])
    if not 0<=h<=4:
        raise ValueError("Invalid development support")
    # For unraised controls, recess the insert under the original floor.
    pos=[.340,.115,.009-.0025+(.001*h if h else -.0015)]
    obj=env.scene.shim
    obj.write_root_pose_to_sim(torch.tensor([[*pos,1.,0.,0.,0.]],device=obj.device,dtype=torch.float32))
    obj.reset()
    env.scene.surface.Set(Gf.Vec3d(*pos))
    start=env.prepare(dict(jitter=row["jitter"],mode="free",gap=None))
    obj.update(1/30)
    actual=obj.data.root_link_state_w[0,:3].detach().cpu().numpy()
    if np.max(np.abs(actual-pos))>1e-6 or not np.allclose(env.scene.surface.Get(),pos,atol=1e-7,rtol=0):
        raise ValueError("Inconsistent setup")
    return start


def staged(env,row):
    import torch
    from .review_scene import images,place_reference
    prepare(env,row)
    first=images(env)
    arm=env.scene.robot
    target=torch.tensor([row["anchor"]],device=env.rest.device,dtype=torch.float32)
    arm.write_joint_state_to_sim(target,torch.zeros_like(target))
    arm.set_joint_position_target(target)
    arm.reset()
    place_reference(env,row["position"],[0.,0.,row["yaw"]])
    for _ in range(45):
        env.scene.step(target,render=False)
    env.warm(8)
    return first,images(env),env.read()
