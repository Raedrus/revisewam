"""Independent staged review cases. This setup code is never imported by a judge."""
import math
import numpy as np


def place_reference(env, xyz, rpy):
    """An assigned start is never treated as evidence of where the tab settles."""
    import torch
    from scipy.spatial.transform import Rotation
    if xyz is None:
        return
    obj=env.scene.payload
    quat=Rotation.from_euler("xyz",rpy,degrees=True).as_quat()
    pose=torch.as_tensor([[*xyz,quat[3],*quat[:3]]],device=obj.device,dtype=torch.float32)
    obj.write_root_pose_to_sim(pose)
    obj.write_root_velocity_to_sim(torch.zeros((1,6),device=obj.device))
    obj.reset()


def images(env):
    rgb,_=env.capture()
    return {k:np.ascontiguousarray(rgb[k]).copy() for k in ("comparison","workspace")}


def generate(env,assignment):
    env.reset(assignment["jitter"])
    before=images(env)
    place_reference(env,assignment["position"],assignment["rpy"])
    for _ in range(45):
        env.scene.step(env.rest,render=False)
    env.warm(8)
    after=images(env)
    return before,after
