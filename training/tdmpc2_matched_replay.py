"""Matched replay intervention for native TD-MPC2 pickup and hold."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tdmpc2-native-archive/matched-replay-v1"
ARCHIVE = ROOT / "outputs/task1_rig2"
ARCHIVE_RGB = ROOT / "outputs/task1_tdmpc2_rig2_cache"
ORIGINAL = OUT.parent / "run-01/final.pt"
BRANCHES = ("nominal", "early_close", "miss", "frozen_planner")
TRAINING_SEED = 1723


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(*, native_pixels=False):
    plan = read(ARCHIVE / "plan.json")
    train = [row for row in plan if row["split"] == "train" and row["cohort"] == "demonstration"]
    random.Random(32641).shuffle(train)
    rng = random.Random(902173)
    eval_layouts = [
        dict(layout_id=f"fresh_{i:02}", cube_offset_xy_m=[rng.uniform(-.03, .03) for _ in range(2)],
             pad_offset_xy_m=[rng.uniform(-.03, .03) for _ in range(2)], wall_height_m=rng.uniform(.08, .14))
        for i in range(1, 13)
    ]
    result = dict(collect=train[:12], eval=eval_layouts, branches=list(BRANCHES), collect_ticks=360,
                  eval_ticks=600, seed=TRAINING_SEED, updates=5000, batch=64,
                  replacement_update_fraction=.25, initial_checkpoint_for_collection=digest(ORIGINAL),
                  primary="at least 90 consecutive qualifying unsupported hold ticks",
                  training_observations=["rgb"] if native_pixels else ["rgb", "joints"],
                  scoring="physical unsupported hold and contact; no object pose or scores in control")
    path = OUT / "experiment.json"
    if path.exists():
        assert read(path) == result
    else:
        write(path, result)
    return result


class VisualCollector:
    """Scripted data collector. A calibrated RGB silhouette gives the pickup target."""
    def __init__(self, mode, calibration):
        self.mode = mode
        self.calibration = calibration
        self.waypoints = None
        self.stage = 0
        self.at_target = 0

    def locate(self, image):
        import cv2
        import numpy as np
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation
        from itertools import product

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, (0, 148, 90), (25, 255, 255))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2 or stats[1:, cv2.CC_STAT_AREA].max() < 45:
            raise RuntimeError("No saturated orange workpiece in workspace RGB")
        label = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
        y, x = np.nonzero(labels == label)
        pixel = np.array([x.mean(), y.mean()])
        eye = np.asarray(self.calibration["workspace_pos_m"])
        rot = Rotation.from_quat(np.roll(self.calibration["workspace_quat_ros_wxyz"], -1))
        k = np.asarray(self.calibration["K"]["workspace"])
        ray = rot.apply(np.linalg.solve(k, [*pixel, 1]))
        # Workpiece dimensions and table plane are measured fixture constants.
        z = .025
        seed = eye + (z - eye[2]) / ray[2] * ray
        corners = np.array(list(product((-.025, .025), repeat=3)))

        def residual(xy):
            xyz = rot.inv().apply(corners + [*xy, z] - eye)
            p = xyz @ k.T
            hull = cv2.convexHull((p[:, :2] / p[:, 2:]).astype(np.float32))
            m = cv2.moments(hull)
            return np.array([m["m10"], m["m01"]]) / m["m00"] - pixel

        sol = least_squares(residual, seed[:2], diff_step=.001, max_nfev=20)
        return sol.x

    def action(self, rgb, robot_feedback):
        import numpy as np
        if self.waypoints is None:
            x, y = self.locate(rgb)
            if self.mode == "miss":
                y -= .080
            approach_gap = 0. if self.mode == "early_close" else .04
            self.waypoints = [((x, y, .25), approach_gap, 8), ((x, y, .127), approach_gap, 8),
                              ((x, y, .127), 0., 25), ((x, y, .32), 0., 0)]
        position, aperture, dwell = self.waypoints[self.stage]
        hand, quat = robot_feedback
        if self.stage < len(self.waypoints) - 1:
            near = np.linalg.norm(np.asarray(position) - hand) < .002 and abs(quat[1]) > .9997
            self.at_target = self.at_target + 1 if near else 0
            if self.at_target >= dwell:
                self.stage += 1
                self.at_target = 0
        return position, aperture


def run_scene(stage, index, variant, *, native_pixels=False):
    import numpy as np
    import torch
    from isaaclab.utils.math import quat_apply_inverse
    from tensordict import TensorDict
    from sim.record import joint_target
    from sim.scene import CarryScene
    from training.eval_pilot import camera_pair
    from training.rerender_pilot import apply_rig
    from training.tdmpc2_train import DELTA_LIMIT, FINGER_LIMIT, hold_reward, upstream_agent
    from training.grasp_eval import video_stream

    torch.set_num_threads(1)
    spec = protocol(native_pixels=native_pixels)
    collecting = stage == "collect"
    layout = spec[stage][index]
    label = layout["layout_id"]
    variants = BRANCHES if collecting else ((variant,) if variant else ("archive", "matched"))
    ticks = spec["collect_ticks" if collecting else "eval_ticks"]
    scene = CarryScene(cube_offset_xy=layout["cube_offset_xy_m"], pad_offset_xy=layout["pad_offset_xy_m"],
                       wall_height=layout["wall_height_m"], record_contacts=True)
    apply_rig(scene)
    arm = scene.robot
    limits = arm.data.soft_joint_pos_limits[0, :7].cpu()
    calibration = read(ARCHIVE / "episodes/episode_001/episode.json")
    calibration = {key: calibration[key] for key in ("K", "workspace_pos_m", "workspace_quat_ros_wxyz")}
    scale = torch.tensor([3.] * 7 + [.04] * 2)
    for branch in variants:
        dest = OUT / stage / label / branch
        if (dest / "score.json").exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        scene.reset()
        for _ in range(15):
            scene.step(arm.data.default_joint_pos, render=False)
        for _ in range(8):
            scene.sim.render()
        checkpoint = None
        if not collecting or branch == "frozen_planner":
            checkpoint = ORIGINAL if collecting else OUT / branch / "final.pt"
            agent, _ = upstream_agent(1, 64, 1, 548, native_pixels=native_pixels)
            agent.load(str(checkpoint))
            agent.model.eval()
            collector = None
            from common.math import two_hot_inv
            first_latent = None
            estimate = agent._estimate_value

            def capture(z, actions, task):
                nonlocal first_latent
                if first_latent is None:
                    first_latent = z[:1].clone()
                return estimate(z, actions, task)

            agent._estimate_value = capture
        else:
            collector = VisualCollector(branch, calibration)
        torch.manual_seed(TRAINING_SEED + 99 + index)
        video_context = video_stream(dest / "rollout.mp4") if (not collecting or index == 0) else nullcontext()
        frames, rows = [], []
        history = deque(maxlen=3)
        target = None
        initial_predictions = []
        with video_context as video, torch.no_grad():
            for tick in range(ticks + 1):
                obs = scene.observe()
                pixels = camera_pair(obs["rgb"])
                if native_pixels:
                    pixels = pixels[:3]
                q = torch.tensor(obs["joint_positions"], dtype=torch.float32)
                if tick == 0:
                    history.extend([pixels, pixels])
                    target = q.clone()
                history.append(pixels)
                frames.append(pixels)
                if video is not None:
                    video.write(np.concatenate((obs["rgb"]["workspace"], obs["rgb"]["wrist"]), axis=1).tobytes())
                row = dict(joint_pos=q.tolist(), joint_target_applied=target.tolist())
                if tick < ticks:
                    if collector is None:
                        model_in = torch.from_numpy(np.concatenate(history))
                        if not native_pixels:
                            model_in = TensorDict({"rgb": model_in, "joints": q / scale}, [])
                        if tick < 3:
                            first_latent = None
                        a = agent.act(model_in, t0=tick == 0, eval_mode=True)
                        if tick < 3:
                            logits = agent.model.reward(first_latent, a.cuda()[None], None)
                            initial_predictions.append(two_hot_inv(logits, agent.cfg).item())
                        target = torch.cat(((q[:7] + DELTA_LIMIT*a[:7]).clamp(limits[:, 0], limits[:, 1]),
                                            FINGER_LIMIT*(a[7:]+1)/2))
                    else:
                        hand = arm.data.body_pos_w[0, scene.hand_index].numpy()
                        quat = arm.data.body_quat_w[0, scene.hand_index].numpy()
                        position, aperture = collector.action(obs["rgb"]["workspace"], (hand, quat))
                        target = joint_target(scene, torch.tensor(position, dtype=torch.float32), aperture)[0]
                        target[:7].clamp_(limits[:, 0], limits[:, 1])
                    assert torch.isfinite(target).all()
                # Simulator object state is recorded solely for reward and evaluation.
                cube = scene.cube.data.root_pos_w
                rel = quat_apply_inverse(arm.data.body_quat_w[:, scene.hand_index],
                                         cube - arm.data.body_pos_w[:, scene.hand_index])[0]
                row.update(cube_pos_m=cube[0].tolist(), cube_pos_in_hand_m=rel.tolist(),
                           contact_substeps=list(scene.contact_substeps))
                rows.append(row)
                if tick < ticks:
                    scene.step(target[None], render=False)
        r = hold_reward(rows)
        contact = np.asarray([row["contact_substeps"] for row in rows])
        q = np.asarray([row["joint_pos"] for row in rows])
        open_commands = np.asarray([row["joint_target_applied"] for row in rows])
        np.save(dest / "rgb.npy", np.stack(frames))
        (dest / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        s = dict(layout=label, branch=branch, ticks=ticks, verified_hold=bool(r.any()),
                 positive_ticks=int(r.sum()), first_reward=int(np.argmax(r)) if r.any() else None,
                 gripper_wall_ticks=int(((contact & 2) != 0).any(1).sum()),
                 cube_contact_ticks=int(((contact & 4) != 0).any(1).sum()),
                 max_cube_rise_mm=1000*(max(row["cube_pos_m"][2] for row in rows) - rows[0]["cube_pos_m"][2]),
                 first_target_fingers_mm=(1000*open_commands[1, 7:]).tolist(),
                 empty_close_ticks=int(((q[:, 7:] < .005).all(1) & ~((contact & 4) != 0).any(1)).sum()),
                 first_three_predicted_immediate_rewards=initial_predictions,
                 checkpoint_sha256=digest(checkpoint) if checkpoint else None)
        write(dest / "score.json", s)
        print(s, flush=True)


def panel(stage, workers, ids, variant, *, native_pixels=False):
    spec = protocol(native_pixels=native_pixels)
    jobs = range(len(spec[stage])) if ids is None else ids
    def run(index):
        log = OUT / f"{stage}-{index:02}.log"
        with log.open("a") as stream:
            extra = ["--variant", variant] if variant else []
            if native_pixels:
                extra.extend(["--native-pixels", "--run-dir", str(OUT)])
            subprocess.run([sys.executable, "-u", "-m", "training.tdmpc2_matched_replay", stage,
                            "--index", str(index), *extra],
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=850)
        label = spec[stage][index]["layout_id"]
        scores = list((OUT / stage / label).glob("*/score.json"))
        if variant:
            scores = [p for p in scores if p.parent.name == variant]
        expected = len(BRANCHES) if stage == "collect" else 1 if variant else 2
        assert len(scores) == expected, f"Incomplete {label}. Inspect {log}"
        print(stage, label, [(read(p)["branch"], read(p)["verified_hold"]) for p in sorted(scores)], flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, jobs))


def matched_train(*, native_pixels=False, run_dir=None):
    import numpy as np
    import torch
    from tensordict import TensorDict
    from training.tdmpc2_train import DELTA_LIMIT, FINGER_LIMIT, episode, hold_reward, upstream_agent
    from training.tdmpc2_train import ROOT as TRAIN_ROOT

    assert ROOT == TRAIN_ROOT
    spec = protocol()
    torch.manual_seed(spec["seed"])
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    index = [e for e in read(ARCHIVE / "index.json") if e["split"] == "train"]
    lengths = [e["frames"] for e in index]
    agent, archive = upstream_agent(spec["updates"], spec["batch"], sum(lengths),
                                    int(np.median(lengths)) - 1, native_pixels=native_pixels)
    initial = hashlib.sha256()
    for parameter in agent.model.parameters():
        initial.update(parameter.detach().cpu().numpy().tobytes())
    from common.buffer import Buffer
    cfg = archive.cfg.copy()
    cfg.steps = cfg.buffer_size = len(spec["collect"])*len(BRANCHES)*(spec["collect_ticks"] + 1)
    matched = Buffer(cfg)
    for e in index:
        archive.add(episode(e, ARCHIVE, ARCHIVE_RGB, native_pixels=native_pixels)[0])
    scores = []
    reset_errors = []
    for e in spec["collect"]:
        base_rgb, base_q = None, None
        for branch in BRANCHES:
            path = OUT / "collect" / e["layout_id"] / branch
            rgb = np.load(path / "rgb.npy")
            rows = [json.loads(s) for s in (path / "trace.jsonl").read_text().splitlines()]
            q = np.asarray([r["joint_pos"] for r in rows], np.float32)
            command = np.asarray([r["joint_target_applied"] for r in rows], np.float32)
            if base_rgb is None:
                base_rgb, base_q = rgb[0].astype(np.float32), q[0]
            reset_errors.append((float(np.abs(rgb[0] - base_rgb).mean()), float(np.abs(q[0] - base_q).max())))
            n = len(rows)
            assert n == spec["collect_ticks"] + 1 and rgb.shape == (n, 6, 64, 64)
            ix = np.maximum(0, np.arange(n)[:, None] + [-2, -1, 0])
            cameras = rgb[:, :3] if native_pixels else rgb
            obs = torch.from_numpy(cameras[ix].reshape(n, -1, 64, 64))
            if not native_pixels:
                obs = TensorDict({"rgb": obs,
                                  "joints": torch.from_numpy(q / np.array([3]*7 + [.04]*2, np.float32))}, [n])
            a = np.full_like(q, np.nan)
            a[1:, :7] = (command[1:, :7] - q[:-1, :7])/DELTA_LIMIT
            a[1:, 7:] = 2*command[1:, 7:]/FINGER_LIMIT - 1
            assert np.isfinite(a[1:]).all() and np.abs(a[1:]).max() < 1.00002
            r = hold_reward(rows)
            scores.append(read(path / "score.json"))
            assert int(r.sum()) == scores[-1]["positive_ticks"]
            r[0] = np.nan
            end = np.zeros(n, np.float32)
            end[0] = np.nan
            matched.add(TensorDict({"obs": obs, "action": torch.from_numpy(a.clip(-1, 1)),
                                    "reward": torch.from_numpy(r), "terminated": torch.from_numpy(end)}, [n]))
    archive.sample()  # Match the startup batch draw in the archive-only entry point.
    run = run_dir if run_dir is not None else OUT / "matched"
    run.mkdir()
    write(run / "dataset.json", dict(scores=scores, reset_errors=reset_errors, init_hash=initial.hexdigest()))
    assert max(q_error for _, q_error in reset_errors) < .001
    assert any(s["verified_hold"] for s in scores) and any(s["empty_close_ticks"] for s in scores)
    with (run / "metrics.jsonl").open("w") as log:
        for step in range(1, spec["updates"] + 1):
            source = "matched" if step % 4 == 0 else "archive"
            metrics = {k: float(v) for k, v in agent.update(matched if source == "matched" else archive).items()}
            assert all(np.isfinite(x) for x in metrics.values()), step
            if step == 1 or step % 100 == 0:
                log.write(json.dumps(dict(update=step, source=source, **metrics)) + "\n")
                log.flush()
                print(step, metrics["total_loss"], flush=True)
    agent.save(str(run / "final.pt"))
    agent.load(str(run / "final.pt"))
    write(run / "complete.json", dict(updates=spec["updates"], matched_updates=spec["updates"]//4,
                                     archive_updates=spec["updates"]*3//4, native_pixels=native_pixels,
                                     sha256=digest(run/"final.pt")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["collect", "train", "eval"])
    p.add_argument("--index", type=int)
    p.add_argument("--ids", type=int, nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--variant", choices=["archive", "matched"])
    p.add_argument("--native-pixels", action="store_true")
    p.add_argument("--run-dir", type=Path)
    args = p.parse_args()
    if args.variant and args.stage != "eval":
        p.error("--variant requires eval")
    if (args.native_pixels or args.run_dir) and args.stage == "collect":
        p.error("--native-pixels and --run-dir require train or eval")
    if args.stage == "eval" and args.run_dir is not None and not args.native_pixels:
        p.error("a separate evaluation root requires --native-pixels")
    if args.native_pixels and args.run_dir is None:
        p.error("--native-pixels requires a separate --run-dir")
    if args.stage == "train":
        matched_train(native_pixels=args.native_pixels, run_dir=args.run_dir)
    elif args.index is None:
        if args.run_dir is not None:
            OUT = args.run_dir.absolute()
        panel(args.stage, args.workers, args.ids, args.variant, native_pixels=args.native_pixels)
    else:
        from isaaclab.app import AppLauncher
        app = AppLauncher(headless=True, enable_cameras=True,
                          kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false").app
        try:
            if args.run_dir is not None:
                OUT = args.run_dir.absolute()
            run_scene(args.stage, args.index, args.variant, native_pixels=args.native_pixels)
        except BaseException:
            import traceback
            import os
            traceback.print_exc()
            sys.stderr.flush()
            os._exit(1)
        app.close(wait_for_replicator=False, skip_cleanup=True)
