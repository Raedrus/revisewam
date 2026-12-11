"""Record a scripted top-down pick, transfer over the divider, and release."""
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from isaaclab.utils.math import compute_pose_error, quat_apply_inverse
from scipy.spatial.transform import Rotation

from .scene import CONTROL_DECIMATION, CUBE_SIDE, DIVIDER_SIZE, GOAL_SIDE, PAD_SIZE, PHYSICS_DT, CarryScene
from .skill_labels import SKILL_BY_PHASE, skill_segments
from .wrist_mount import DEFAULT_WRIST, LEGACY_WRIST

FPS = round(1 / (CONTROL_DECIMATION * PHYSICS_DT))


def joint_target(scene, position, aperture):
    """Damped Jacobian IK for the Panda hand. Aperture is the target for each finger."""
    arm = scene.robot
    hand = scene.hand_index
    top_down = torch.tensor([[0., 1., 0., 0.]])
    dp, dr = compute_pose_error(arm.data.body_pos_w[:, hand], arm.data.body_quat_w[:, hand],
                                position.unsqueeze(0), top_down)
    error = torch.cat((dp, dr), dim=1)[0]
    jac = arm.root_physx_view.get_jacobians()[0, hand - 1, :, :7]
    dq = jac.T @ torch.linalg.solve(jac @ jac.T + 0.03**2 * torch.eye(6), error)
    dq *= min(1., 0.055 / max(0.0001, dq.abs().max().item()))
    target = arm.data.joint_pos.clone()
    target[0, :7] += dq
    target[0, 7:] = aperture
    return target


def make_preview(directory, width, phases):
    filters = ["pad=iw:ih+48:0:48:color=0x182430", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    def label(caption, x, size=19):
        return f"drawtext=text='{caption}':fontcolor=white:fontsize={size}:x={x}:y=(48-th)/2"
    filters += [label("Workspace RGB", 14), label("Wrist RGB", width + 14)]
    for phase in phases:
        filters.append(label(phase["name"], "w-tw-14", 17) +
                       f":enable='between(n,{phase['first_frame']},{phase['last_frame']})'")
    subprocess.run([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(directory / "rgb.mkv"), "-vf", ",".join(filters),
        "-an", "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(directory / "episode.mp4"),
    ], check=True)


def assess(frames, scene, stop_reason):
    center = np.array([f["cube_pos_m"] for f in frames])
    quat = np.array([f["cube_quat_wxyz"] for f in frames])
    rotation = Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_matrix()
    half_extent = abs(rotation).sum(axis=2) * CUBE_SIDE / 2
    bottom = center[:, 2] - half_extent[:, 2]
    overlaps = np.all(abs(center[:, :2] - scene.divider_center[:2])
                      <= half_extent[:, :2] + np.array(scene.divider_size[:2]) / 2, axis=1)
    clearance = float(bottom[overlaps].min() - scene.divider_size[2]) if overlaps.any() else None
    pad_top = scene.pad_center[2] + PAD_SIZE[2] / 2
    footprint = abs(center[:, :2] - scene.pad_center[:2]) + half_extent[:, :2]
    inside_pad = np.all(footprint[-1] <= np.array(PAD_SIZE[:2]) / 2)
    # For an axis-aligned square this is the signed clearance of the outermost projected cube corner.
    margins = GOAL_SIDE / 2 - footprint.max(axis=1)
    final_margin = float(margins[-1])
    settle_margin = float(margins[-(FPS // 2):].min())
    inside_goal = settle_margin >= -1e-6
    rest_drift = float(np.linalg.norm(center[-FPS//2:] - center[-1], axis=1).max())
    released = (any(f["phase"] == "Release" for f in frames) and min(frames[-1]["joint_pos"][-2:]) > 0.035 and
                frames[-1]["hand_pos_m"][2] > center[-1, 2] + 0.15)
    place_success = bool(not stop_reason and inside_goal and released and
                         abs(bottom[-1] - pad_top) < 0.002 and rest_drift < 0.001)
    wall_cube = any(m & 1 for f in frames for m in f["contact_substeps"])
    wall_gripper = any(m & 2 for f in frames for m in f["contact_substeps"])
    lifted = [f for f in frames if f["phase"] == "Lift"]
    carried = [f for f in frames if f["skill"] == "carry"]
    pick_success = bool(lifted and lifted[-1]["cube_held"] and lifted[-1]["cube_pos_m"][2] > 0.10)
    retained = bool(all(f["cube_held"] for f in carried)) if carried else None
    carry_success = (bool(retained and carried[-1]["phase"] == "Cross divider"
                    and stop_reason != "timeout:Cross divider"
                    and not any(m & 3 for f in carried for m in f["contact_substeps"])) if carried else None)
    success = pick_success and carry_success and place_success and clearance is not None and clearance > 0 and not (wall_cube or wall_gripper)
    return {"success": bool(success), "min_cube_clearance_over_divider_m": clearance,
            "final_cube_center_m": center[-1].tolist(), "final_footprint_inside_pad": bool(inside_pad),
            "final_footprint_inside_goal": final_margin >= -1e-6, "final_goal_margin_m": final_margin,
            "min_goal_margin_last_half_second_m": settle_margin,
            "final_bottom_above_pad_m": float(bottom[-1] - pad_top), "gripper_released": bool(released),
            "max_drift_last_half_second_m": rest_drift, "pick_success": pick_success,
            "carry_success": carry_success, "place_success": place_success if any(f["skill"] == "place" for f in frames) else None,
            "cube_retained_during_observed_carry": retained, "cube_wall_contact": wall_cube,
            "gripper_wall_contact": wall_gripper, "stop_reason": stop_reason}


def capture(scene, directory, width, height, place_offset_xy, trial=None):
    from contextlib import closing
    arm = scene.robot
    rest = arm.data.default_joint_pos.clone()
    for _ in range(15):
        scene.step(rest)
    for _ in range(8):
        scene.sim.render()
    pick_x, pick_y = scene.cube.data.root_pos_w[0, :2].tolist()
    pick_y += (trial or {}).get("grasp_offset_y_m", 0.0)
    place_x = scene.pad_center[0] + place_offset_xy[0]
    place_y = scene.pad_center[1] + place_offset_xy[1]
    carry_height = (trial or {}).get("carry_height_m", 0.32)
    # Hold times give contact and release time to settle. Each move must also reach its pose.
    waypoints = [
        ("Start", None, 0.04, 15),
        ("Approach", (pick_x, pick_y, 0.25), 0.04, 8),
        ("Descend", (pick_x, pick_y, 0.127), 0.04, 8),
        ("Grasp", (pick_x, pick_y, 0.127), 0.0, 25),
        ("Lift", (pick_x, pick_y, 0.32), 0.0, 8),
        ("Cross divider", (place_x, place_y, carry_height), 0.0, 8),
        ("Lower", (place_x, place_y, 0.139), 0.0, 8),
        ("Release", (place_x, place_y, 0.139), 0.04, 24),
        ("Retreat", (place_x - 0.05, place_y, 0.35), 0.04, 8),
        ("Settle", (place_x - 0.05, place_y, 0.35), 0.04, 24),
    ]
    if carry_height != 0.32:
        waypoints.insert(5, ("Set carry height", (pick_x, pick_y, carry_height), 0.0, 8))
    frames, phases = [], []
    stop_reason = None
    command = ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{2*width}x{height}", "-framerate", str(FPS), "-i", "pipe:0", "-an", "-c:v",
               "libx264rgb", "-threads", "3", "-preset", "ultrafast", "-crf", "0", str(directory / "rgb.mkv")]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as writer, closing(writer.stdin) as stream:
        for name, xyz, aperture, min_ticks in waypoints:
            first = len(frames)
            position = torch.tensor(xyz) if xyz is not None else None
            for tick in range(1, 241):
                target = rest if position is None else joint_target(scene, position, aperture)
                scene.step(target)
                obs = scene.observe()
                rgb = obs["rgb"]
                stream.write(np.concatenate((rgb["workspace"], rgb["wrist"]), axis=1).tobytes())
                wrist = scene.cameras["wrist"].data
                hand_pos = arm.data.body_pos_w[:, scene.hand_index]
                hand_quat = arm.data.body_quat_w[:, scene.hand_index]
                relative = quat_apply_inverse(hand_quat, scene.cube.data.root_pos_w - hand_pos)[0].tolist()
                held = np.linalg.norm(np.array(relative) - (0., 0., 0.103)) <= 0.045 and max(obs["joint_positions"][-2:]) < 0.035
                frames.append({"frame": len(frames), "time_s": len(frames) / FPS, "sim_step": obs["step"],
                               "skill": SKILL_BY_PHASE[name], "contact_substeps": list(scene.contact_substeps),
                               "hand_quat_wxyz": hand_quat[0].tolist(), "cube_pos_in_hand_m": relative, "cube_held": bool(held),
                               "phase": name, "joint_target_applied": target[0].tolist(),
                               "joint_pos": obs["joint_positions"], "hand_pos_m": arm.data.body_pos_w[0, scene.hand_index].tolist(),
                               "cube_pos_m": scene.cube.data.root_pos_w[0].tolist(),
                               "cube_quat_wxyz": scene.cube.data.root_quat_w[0].tolist(),
                               "wrist_pos_m": wrist.pos_w[0].tolist(), "wrist_quat_ros_wxyz": wrist.quat_w_ros[0].tolist()})
                hand = arm.data.body_pos_w[0, scene.hand_index]
                oriented = abs(arm.data.body_quat_w[0, scene.hand_index, 1].item()) > 0.9997
                arrived = position is None or ((position-hand).norm().item() < 0.0015 and oriented)
                if arrived and tick >= min_ticks:
                    break
            else:
                stop_reason = "timeout:" + name
            phases.append({"name": name, "first_frame": first, "last_frame": len(frames)-1})
            if name == "Lift" and (not frames[-1]["cube_held"] or frames[-1]["cube_pos_m"][2] <= 0.10):
                stop_reason = stop_reason or "failed_pick"
            if stop_reason:
                break
            print(f"{name}: {len(frames)} frames", flush=True)
    if writer.returncode:
        raise RuntimeError(f"RGB encoder exited with status {writer.returncode}")
    with (directory / "trajectory.jsonl").open("w") as f:
        for frame in frames:
            f.write(json.dumps(frame, separators=(",", ":")) + "\n")
    workspace = scene.cameras["workspace"].data
    wrist_cfg = scene.cameras["wrist"].cfg
    result = assess(frames, scene, stop_reason)
    manifest = {"task": "carry_cube_over_divider", "controller": "scripted state-based differential IK",
                "trial": trial, "contact_mask_bits": {"cube_wall": 1, "gripper_wall": 2, "cube_gripper": 4,
                                                       "cube_table": 8, "cube_pad": 16},
                "physics_hz": round(1 / PHYSICS_DT), "divider_height_m": scene.divider_size[2],
                "goal_square": {"center_xy_m": scene.pad_center[:2], "inner_side_m": GOAL_SIDE,
                                "pad_top_z_m": scene.pad_center[2] + PAD_SIZE[2] / 2},
                "initial_cube_xy_m": frames[0]["cube_pos_m"][:2], "commanded_place_xy_m": [place_x, place_y],
                "fps": FPS, "frames": len(frames), "per_view_wh": [width, height],
                "rgb_layout": ["workspace", "wrist"], "joint_order": arm.joint_names,
                "action_alignment": "joint target applied for the control interval ending at this frame",
                "wrist_mount": {"profile": scene.wrist_profile, "parent": "panda_hand",
                                "position_hand_m": wrist_cfg.offset.pos,
                                "orientation_hand_ros_wxyz": wrist_cfg.offset.rot,
                                "focal_length_mm": wrist_cfg.spawn.focal_length,
                                "horizontal_aperture_mm": wrist_cfg.spawn.horizontal_aperture},
                "K": {name: cam.data.intrinsic_matrices[0].tolist() for name, cam in scene.cameras.items()},
                "workspace_profile": scene.workspace_profile, "workspace_pos_m": workspace.pos_w[0].tolist(),
                "workspace_quat_ros_wxyz": workspace.quat_w_ros[0].tolist(),
                "phases": phases, "skills": skill_segments(phases, result, not trial or trial["cohort"] == "demonstration"),
                "result": result}
    (directory / "episode.json").write_text(json.dumps(manifest, indent=2) + "\n")
    make_preview(directory, width, phases)
    return manifest["result"]


def record_episode(destination, width, height, *, cube_offset_xy=(0.0, 0.0), place_offset_xy=(0.0, 0.0), trial=None, wrist_profile=None, workspace_profile=None):
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Choose a new episode directory: {destination}")
    if wrist_profile is None:
        # The original pilot plan predates camera profiles and used the oblique mount.
        wrist_profile = trial.get("wrist_profile", LEGACY_WRIST) if trial is not None else DEFAULT_WRIST
    if workspace_profile is None:
        workspace_profile = trial.get("workspace_profile", "wide_diagonal") if trial is not None else "front_oblique"
    scene = CarryScene(width, height, workspace_profile=workspace_profile, cube_offset_xy=cube_offset_xy, record_contacts=True, wrist_profile=wrist_profile,
                       pad_offset_xy=(trial or {}).get("pad_offset_xy_m", (0., 0.)),
                       wall_height=(trial or {}).get("wall_height_m", DIVIDER_SIZE[2]))
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".recording-") as tmp:
        directory = Path(tmp)
        result = capture(scene, directory, width, height, place_offset_xy, trial)
        directory.rename(destination)
    print(f"RECORDED {destination} {result}", flush=True)
