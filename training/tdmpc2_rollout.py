"""Record a frozen TD-MPC2 rollout on the first unique held-out archive layout."""
import argparse
from collections import deque
from contextlib import closing
import hashlib
import json
from pathlib import Path
import subprocess

from isaaclab.app import AppLauncher


def run(run_dir):
    import cv2
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont
    from tensordict import TensorDict
    from isaaclab.utils.math import quat_apply_inverse
    from sim.scene import CarryScene
    from training.eval_pilot import camera_pair
    from training.rerender_pilot import apply_rig
    from training.tdmpc2_train import ROOT, DELTA_LIMIT, FINGER_LIMIT, upstream_agent, hold_reward

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    dataset = ROOT / "outputs/task1_rig2"
    index = json.loads((dataset / "index.json").read_text())
    selected = next(e for e in index if e["split"] == "test")
    protocol = json.loads((run_dir / "protocol.json").read_text())
    assert selected["episode_id"] not in protocol["train_ids"]
    assert selected["layout_id"] in protocol["held_out_layouts"]
    row = json.loads((dataset / selected["path"] / "episode.json").read_text())
    trial = row["trial"]
    train_lengths = [e["frames"] for e in index if e["episode_id"] in protocol["train_ids"]]
    agent, _ = upstream_agent(1, protocol["batch"], 1, int(np.median(train_lengths)) - 1)
    checkpoint = run_dir / "final.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    agent.load(str(checkpoint))
    agent.model.eval()

    out = run_dir / f"rollout-{selected['layout_id']}"
    out.mkdir()
    scene = CarryScene(cube_offset_xy=trial["cube_offset_xy_m"], pad_offset_xy=trial["pad_offset_xy_m"],
                       wall_height=trial["wall_height_m"], wrist_profile=row["wrist_mount"]["profile"],
                       workspace_profile=row["workspace_profile"], record_contacts=True)
    apply_rig(scene)
    for _ in range(15):
        scene.step(scene.robot.data.default_joint_pos, render=False)
    for _ in range(8):
        scene.sim.render()

    arm = scene.robot
    limits = arm.data.soft_joint_pos_limits[0, :7].cpu()
    obs = scene.observe()
    history = deque([camera_pair(obs["rgb"])] * 3, maxlen=3)
    torch.manual_seed(1723 + 99)
    n_steps = 600
    codec = ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", "1280x540", "-framerate", "30", "-i", "pipe:0", "-an", "-threads", "2",
             "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "faststart"]
    video = out / "rollout.mp4"
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    trace = []
    streak = 0
    longest = 0
    scale = torch.tensor([3.] * 7 + [.04, .04])
    with subprocess.Popen([*codec, str(video)], stdin=subprocess.PIPE) as movie, closing(movie.stdin) as pipe:
        with torch.no_grad():
            for t in range(n_steps + 1):
                if t:
                    obs = scene.observe()
                    history.append(camera_pair(obs["rgb"]))
                q = torch.tensor(obs["joint_positions"], dtype=torch.float32)
                # The independent evaluator reads physics. Only RGB and encoders form the planner input.
                cube = scene.cube.data.root_pos_w
                rel = quat_apply_inverse(arm.data.body_quat_w[:, scene.hand_index],
                                         cube - arm.data.body_pos_w[:, scene.hand_index])[0]
                sample = dict(cube_pos_m=cube[0].tolist(), cube_pos_in_hand_m=rel.tolist(),
                              contact_substeps=list(scene.contact_substeps), joint_pos=q.tolist())
                trace.append(sample)
                contact = np.asarray(sample["contact_substeps"])
                valid = t > 0 and ((contact & 4) != 0).all() and ((contact & 25) == 0).all()
                valid = valid and float(cube[0, 2]) > trace[0]["cube_pos_m"][2] + .005
                valid = valid and np.linalg.norm(rel.numpy() - [0, 0, .103]) <= .045
                streak = streak + 1 if valid else 0
                longest = max(streak, longest)
                canvas = Image.new("RGB", (1280, 540), "#172535")
                draw = ImageDraw.Draw(canvas)
                draw.text((12, 7), "Frozen offline TD-MPC2  |  Workspace RGB", font=font, fill="white")
                draw.text((650, 7), "Wrist RGB", font=font, fill="white")
                draw.text((955, 7), f"{selected['layout_id']}    {t/30:05.2f} s", font=font, fill="white")
                canvas.paste(Image.fromarray(obs["rgb"]["workspace"]), (0, 32))
                canvas.paste(Image.fromarray(obs["rgb"]["wrist"]), (640, 32))
                draw.text((12, 515), f"Measured fingers  {q[-2]*1000:.1f} / {q[-1]*1000:.1f} mm",
                          font=font, fill="white")
                draw.text((650, 515), f"Evaluator   Unsupported hold  {streak/30:.2f} s",
                          font=font, fill="white")
                pipe.write(canvas.tobytes())
                if t == n_steps:
                    break
                inp = TensorDict({"rgb": torch.from_numpy(np.concatenate(history)),
                                  "joints": q / scale}, [])
                act = agent.act(inp, t0=t == 0, eval_mode=True)
                assert act.shape == (9,) and torch.isfinite(act).all()
                target = torch.cat(((q[:7]+DELTA_LIMIT*act[:7]).clamp(limits[:, 0], limits[:, 1]),
                                    FINGER_LIMIT * (act[7:]+1)/2))
                sample["normalized_action"] = act.tolist()
                sample["applied_target_next"] = target.tolist()
                scene.step(target[None], render=False)
    if movie.returncode:
        raise RuntimeError("FFmpeg failed")
    reward = hold_reward(trace)
    assert bool(np.any(reward)) == (longest >= 90)
    assert digest == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    score = dict(layout=selected["layout_id"], archive_episode=selected["episode_id"],
                 checkpoint_sha256=digest, decisions=n_steps, verified_hold=bool(np.any(reward)),
                 longest_unsupported_hold_s=longest/30,
                 peak_cube_rise_mm=1000*(max(t["cube_pos_m"][2] for t in trace)-trace[0]["cube_pos_m"][2]),
                 finger_contact_ticks=sum(bool(np.any(np.asarray(t["contact_substeps"]) & 4)) for t in trace),
                 observation_fields=["rgb", "joints"])
    (out / "score.json").write_text(json.dumps(score, indent=2))
    (out / "trace.jsonl").write_text("".join(json.dumps(t)+"\n" for t in trace))
    print(json.dumps(score), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    app = AppLauncher(headless=True, enable_cameras=True,
                      kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false").app
    try:
        run(args.run)
    finally:
        app.close()
