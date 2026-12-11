"""Launch a tabletop scene, capture synchronized RGB and optionally inspect it in the GUI."""
import argparse
import json
from pathlib import Path

from .wrist_mount import DEFAULT_WRIST, WRIST_MOUNTS
from .workspace_mount import WORKSPACE_MOUNTS

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="Keep the Isaac viewport running after capture")
    mode.add_argument("--record", type=Path, metavar="NEW_DIR", help="Record one scripted cube transfer")
    parser.add_argument("--cube-offset", type=float, nargs=2, metavar=("X", "Y"),
                        help="Recording: initial cube offset on the tabletop, in metres")
    parser.add_argument("--place-offset", type=float, nargs=2, metavar=("X", "Y"),
                        help="Recording: commanded placement offset from the goal centre, in metres")
    parser.add_argument("--trial-file", type=Path, help="Collection runner's per-episode settings")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixture", choices=("A", "B"), help="Preview the long-tab fixture instead of the cube task")
    parser.add_argument("--rack-side", choices=("left", "right"), help="Place the rack on this side of the workspace image")
    parser.add_argument("--lip-end", choices=("near", "far"), help="End of the opening carrying the removable lip")
    parser.add_argument("--tab-yaw", type=float, help="Initial tabletop presentation in degrees")
    parser.add_argument("--workspace-profile", choices=WORKSPACE_MOUNTS)
    parser.add_argument("--wrist-profile", choices=WRIST_MOUNTS, help="Hand-mounted RGB calibration")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    if min(args.width, args.height) < 64:
        parser.error("use at least 64 pixels on each image axis")
    if not args.record and (args.cube_offset or args.place_offset):
        parser.error("--cube-offset and --place-offset require --record")
    if args.fixture and (args.record or args.trial_file):
        parser.error("the cube recorder and trial files apply only to the cube task")
    if not args.fixture and any(v is not None for v in (args.rack_side, args.lip_end, args.tab_yaw)):
        parser.error("rack layout options require --fixture")
    if args.fixture:
        args.rack_side = args.rack_side or "right"
        args.lip_end = args.lip_end or "near"
        args.tab_yaw = args.tab_yaw or 0.
        layout = f"{args.fixture}-{args.rack_side}-{args.lip_end}-yaw{args.tab_yaw:g}"
        args.output = args.output or ROOT / "outputs" / "fixture-preview" / layout
    else:
        args.output = args.output or ROOT / "outputs" / "scene_smoke"
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=not args.gui, enable_cameras=True).app
    try:
        if args.fixture:
            from .rack_scene import capture_preview
            capture_preview(args, app)
        elif args.record:
            from .record import record_episode
            trial = json.loads(args.trial_file.read_text()) if args.trial_file else None
            record_episode(args.record, args.width, args.height,
                           cube_offset_xy=(trial or {}).get("cube_offset_xy_m", args.cube_offset or (0., 0.)),
                           place_offset_xy=(trial or {}).get("place_offset_xy_m", args.place_offset or (0., 0.)), trial=trial,
                           wrist_profile=args.wrist_profile, workspace_profile=args.workspace_profile)
        else:
            run(args, app)
    except Exception:
        import traceback
        import os
        import sys
        traceback.print_exc()
        sys.stderr.flush()
        # Kit's fast shutdown exits with success even after a Python exception.
        os._exit(1)
    app.close(wait_for_replicator=False, skip_cleanup=True)


def run(args, app):
    import numpy as np
    from PIL import Image
    import torch
    from isaaclab.utils.math import quat_apply_inverse, subtract_frame_transforms
    from .scene import CarryScene, CUBE_SIDE, DIVIDER_CENTER, DIVIDER_SIZE, GOAL_SIDE, PAD_CENTER, PHYSICS_DT, CONTROL_DECIMATION

    scene = CarryScene(args.width, args.height, wrist_profile=args.wrist_profile or DEFAULT_WRIST, workspace_profile=args.workspace_profile or "front_oblique")
    rest = scene.robot.data.default_joint_pos.clone()
    args.output.mkdir(parents=True, exist_ok=True)
    camera_meta = {}
    snapshots = {}
    for _ in range(15):
        scene.step(rest)
    for _ in range(12):
        scene.sim.render()

    def capture(suffix):
        # Let both render products consume the final USD/Fabric transforms without stepping physics.
        for _ in range(4):
            scene.sim.render()
        obs = scene.observe()
        for name, pixels in obs.pop("rgb").items():
            if pixels.shape != (args.height, args.width, 3) or pixels.dtype != np.uint8 or pixels.std() < 4:
                raise RuntimeError(f"Invalid {name} RGB frame: {pixels.shape}, {pixels.dtype}, std={pixels.std()}")
            snapshots[f"{name}{suffix}.png"] = pixels
        obs["time_s"] = obs["step"] * PHYSICS_DT * CONTROL_DECIMATION
        obs["cube_center_m"] = scene.cube.data.root_pos_w[0].tolist()
        obs["cameras"] = {}
        for name, camera in scene.cameras.items():
            data = camera.data
            cube_in_view = quat_apply_inverse(data.quat_w_ros, scene.cube.data.root_pos_w - data.pos_w)[0]
            projection = data.intrinsic_matrices[0] @ cube_in_view
            u, v = (projection[:2] / projection[2]).tolist()
            if cube_in_view[2] <= 0 or not (0 <= u < args.width and 0 <= v < args.height):
                raise RuntimeError(f"Cube outside {name} camera frustum at pixel {(u, v)}")
            obs["cameras"][name] = {
                "cube_center_pixel_uv": [u, v],
                "position_world_m": data.pos_w[0].tolist(),
                "orientation_world_ros_wxyz": data.quat_w_ros[0].tolist(),
                "K_pixels": data.intrinsic_matrices[0].tolist(),
            }
        hand_position = scene.robot.data.body_pos_w[:, scene.hand_index]
        hand_rotation = scene.robot.data.body_quat_w[:, scene.hand_index]
        wrist = scene.cameras["wrist"].data
        offset, rotation = subtract_frame_transforms(hand_position, hand_rotation, wrist.pos_w, wrist.quat_w_ros)
        obs["wrist_mount_hand_frame"] = {"offset_m": offset[0].tolist(), "ros_wxyz": rotation[0].tolist()}
        return obs

    before = capture("")
    moved = rest.clone()
    moved[:, scene.robot.joint_names.index("panda_joint1")] -= 0.16
    for _ in range(25):
        scene.step(moved)
    after = capture("_after")
    for name in scene.cameras:
        delta = np.linalg.norm(np.subtract(after["cameras"][name]["position_world_m"],
                                           before["cameras"][name]["position_world_m"]))
        camera_meta[name] = {"displacement_during_arm_motion_m": float(delta)}
    if camera_meta["workspace"]["displacement_during_arm_motion_m"] > 0.0001:
        raise RuntimeError("Workspace camera moved with the arm")
    if camera_meta["wrist"]["displacement_during_arm_motion_m"] < 0.01:
        raise RuntimeError("Wrist camera did not follow the hand")
    mount_before, mount_after = [sample["wrist_mount_hand_frame"] for sample in (before, after)]
    mount_offset_error = float(np.linalg.norm(np.subtract(mount_before["offset_m"], mount_after["offset_m"])))
    qa, qb = np.asarray(mount_before["ros_wxyz"]), np.asarray(mount_after["ros_wxyz"])
    mount_rotation_error = float(min(np.linalg.norm(qa - qb), np.linalg.norm(qa + qb)))
    if mount_offset_error > 0.001 or mount_rotation_error > 0.002:
        raise RuntimeError(f"Wrist mount is not rigid: {mount_offset_error=}, {mount_rotation_error=}")
    mount = scene.cameras["wrist"].cfg.offset
    mount_q = np.asarray(mount.rot)
    if (np.linalg.norm(np.subtract(mount_before["offset_m"], mount.pos)) > 0.001
            or min(np.linalg.norm(qa - mount_q), np.linalg.norm(qa + mount_q)) > 0.002):
        raise RuntimeError("Rendered wrist pose differs from the configured hand mount")
    camera_meta["wrist"]["mount_translation_error_m"] = mount_offset_error
    camera_meta["wrist"]["mount_quaternion_error"] = mount_rotation_error
    if any(abs(sample["cube_center_m"][2] - CUBE_SIDE/2) > 0.005 for sample in (before, after)):
        raise RuntimeError("Cube did not settle on the table")
    scene.reset()
    if scene.step_index != 0:
        raise RuntimeError("Episode did not reset")
    for _ in range(15):
        scene.step(rest)
    reset_obs = scene.observe()
    if not np.allclose(reset_obs["joint_positions"], before["joint_positions"], atol=0.001):
        raise RuntimeError("Arm did not return to its initial joint configuration")
    if not np.allclose(scene.cube.data.root_pos_w[0].tolist(), before["cube_center_m"], atol=0.001):
        raise RuntimeError("Cube did not return to its start position")
    if not np.allclose(scene.cameras["wrist"].data.pos_w[0].tolist(),
                       before["cameras"]["wrist"]["position_world_m"], atol=0.001):
        raise RuntimeError("Wrist camera did not return to its starting pose")
    metadata = {
        "task": "carry_cube_over_divider", "resolution_wh": [args.width, args.height],
        "gpu": torch.cuda.get_device_name(), "physics_hz": round(1/PHYSICS_DT),
        "control_hz": round(1/(PHYSICS_DT*CONTROL_DECIMATION)), "world_axes": "Z up; table surface z=0",
        "cube_side_m": CUBE_SIDE, "divider_center_m": DIVIDER_CENTER, "divider_size_m": DIVIDER_SIZE,
        "wrist_profile": scene.wrist_profile, "target_pad_center_m": PAD_CENTER, "goal_square_inner_side_m": GOAL_SIDE, "joint_names": scene.robot.joint_names,
        "before": before, "after": after, "checks": camera_meta, "reset_verified": True,
    }
    for filename, pixels in snapshots.items():
        Image.fromarray(pixels).save(args.output / filename)
    (args.output / "scene.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"SCENE_OK {args.output.resolve()} {camera_meta}", flush=True)
    if args.gui:
        while app.is_running():
            if scene.sim.is_playing():
                scene.step(rest)
            else:
                scene.sim.render()


if __name__ == "__main__":
    main()
