"""Synchronized external and eye-in-hand RGB sensors for the tabletop scene."""

import torch
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.sim import PinholeCameraCfg

from .wrist_mount import DEFAULT_WRIST, WRIST_MOUNTS


def make_cameras(hand_path, width, height, wrist_profile=DEFAULT_WRIST, *, compare_workspace=False):
    """Spawn the wrist sensor as a USD child of the moving hand link."""
    eye, optical_rotation = WRIST_MOUNTS[wrist_profile]
    specs = {
        "workspace": ("/World/WorkspaceRGB", 29.0, CameraCfg.OffsetCfg()),
        "wrist": (f"{hand_path}/WristRGB", 19.0, CameraCfg.OffsetCfg(
            # Hand-local camera bracket; ROS optical coordinates (right, down, forward).
            pos=eye, rot=optical_rotation, convention="ros",
        )),
    }
    if compare_workspace:
        specs["comparison"] = ("/World/WorkspaceComparisonRGB", 29.0, CameraCfg.OffsetCfg())
    return {
        name: Camera(CameraCfg(
            prim_path=path,
            offset=offset,
            width=width,
            height=height,
            data_types=["rgb"],
            update_period=0.0,
            update_latest_camera_pose=True,
            spawn=PinholeCameraCfg(
                focal_length=focal,
                horizontal_aperture=36.0,
                clipping_range=(0.015, 12.0),
            ),
        ))
        for name, (path, focal, offset) in specs.items()
    }


def aim_workspace(camera, eye, target):
    """Place the fixed workspace camera. The wrist mount is authored on its parent."""
    camera.set_world_poses_from_view(
        torch.as_tensor(eye, dtype=torch.float32, device=camera.device).reshape(1, 3),
        torch.as_tensor(target, dtype=torch.float32, device=camera.device).reshape(1, 3),
    )


def read_rgb(cameras):
    """Copy a pair of H×W×3 uint8 images after both sensors have been updated."""
    return {
        name: camera.data.output["rgb"][0, ..., :3].detach().cpu().numpy().copy()
        for name, camera in cameras.items()
    }
