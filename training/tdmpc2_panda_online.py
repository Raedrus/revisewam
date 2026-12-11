"""Run the pinned upstream OnlineTrainer on the Panda pixel-observation task."""
import argparse
from collections import deque
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import torch

from .tdmpc2_train import DELTA_LIMIT, FINGER_LIMIT, REVISION, hold_reward, upstream_agent
from .tdmpc2_pickup_reward import DecisionPickupReward, PICKUP_REWARD_SPEC
from .tdmpc2_rgb import camera_pixels


def write_json(path, content):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(content, indent=2) + "\n")
    tmp.replace(path)


def append_json(path, content):
    with path.open("a") as stream:
        stream.write(json.dumps(content) + "\n")


class PandaPixels:
    """Panda observation, action, reward and normal-reset adapter."""

    def __init__(self, scene, args):
        self.scene = scene
        self.directory = args.output
        self.episode_ticks = args.episode_ticks
        self.camera = getattr(args, "camera", "workspace")
        self.control_repeat = getattr(args, "control_repeat", 1)
        self.gripper_action = getattr(args, "gripper_action", "individual")
        self.action_dim = 8 if self.gripper_action == "width" else 9
        self.reward_mode = getattr(args, "reward", "hold")
        if self.reward_mode in ("pickup-progress", "opposition-progress"):
            scene.contact_log.record_fingers = True
        if self.reward_mode == "opposition-progress":
            scene.contact_log.record_contact_points = True
        self.supported_slide_cost = getattr(args, "supported_slide_cost", 0.)
        self.enclosure_weight = getattr(args, "enclosure_weight", .28)
        self.early_hold_reward = getattr(args, "early_hold_reward", 0.)
        self.command_change_cost = getattr(args, "command_change_cost", 0.)
        self.warmup_repeat = getattr(args, "warmup_repeat", 1)
        self.reward_discount = getattr(args, "reward_discount", 1.)
        self.random_chunk = None
        self.best_distance_m = {"train": float("inf"), "eval": float("inf")}
        self.training_layouts = np.random.default_rng(args.seed + 1009)
        self.evaluation_layouts = np.random.default_rng(args.seed + 3001).uniform(
            -.03, .03, size=(args.eval_episodes, 2))
        self.active_evaluation = False
        self.eval_step = None
        self.eval_index = 0
        self.eval_serial = 0
        self.train_index = 0
        self.training_steps = 0
        self.first_hold = {"train": None, "eval": None}
        self.history = deque(maxlen=3)
        self.capture_video = not args.smoke
        self.capture_full_episode = getattr(args, "capture_full_episode", False)
        self.full_eval_observation_cadence = getattr(args, "full_eval_observation_cadence", False)
        self.scene_limits = scene.robot.data.soft_joint_pos_limits[0, :7].cpu()
        self.buffer_callback = None
        self.online_recording = getattr(args, "online_recording", None)

    @contextmanager
    def evaluation(self, step):
        self.active_evaluation = True
        self.eval_step = step
        self.eval_index = 0
        self.eval_serial += 1
        try:
            yield
        finally:
            self.active_evaluation = False
            self.eval_step = None

    def rand_act(self):
        if self.warmup_repeat == 1:
            return torch.empty(self.action_dim).uniform_(-1, 1)
        index = self.decision_tick // self.warmup_repeat
        if self.random_chunk is None or self.random_chunk[0] != index:
            self.random_chunk = (index, torch.empty(self.action_dim).uniform_(-1, 1))
        return self.random_chunk[1]

    def observe(self, *, reset=False, sample_history=True):
        from sim.cameras import read_rgb

        self.q = self.scene.robot.data.joint_pos[0].detach().cpu()
        capture_frame = self.frames is not None and (self.active_evaluation or sample_history)
        full_eval_cadence = self.active_evaluation and self.full_eval_observation_cadence
        if not sample_history and not capture_frame and not full_eval_cadence:
            return None
        self.scene.sim.render()
        capture_pair = capture_frame and self.capture_full_episode
        cameras = self.scene.cameras if capture_pair or full_eval_cadence else {self.camera: self.scene.cameras[self.camera]}
        for sensor in cameras.values():
            sensor.update(1 / 30, force_recompute=True)
        views = read_rgb(cameras)
        image = views[self.camera]
        if capture_frame:
            self.frames.append(np.concatenate((views["workspace"], views["wrist"]), axis=1) if capture_pair else image)
        if sample_history:
            view = camera_pixels(image)
            if reset:
                self.history.clear()
                self.history.extend([view, view])
            self.history.append(view)
            observation = np.concatenate(self.history)
            if self.online_recording is not None:
                self.online_recording.observation(image, observation)
            return torch.from_numpy(observation)
        return None

    def reset(self):
        scene = self.scene
        if self.active_evaluation:
            self.offset = self.evaluation_layouts[self.eval_index]
            self.eval_index += 1
        else:
            self.offset = self.training_layouts.uniform(-.03, .03, size=2)
            self.train_index += 1
        scene.reset()
        pose = scene.cube.data.default_root_state[:, :7].clone()
        pose[0, :2] += torch.as_tensor(self.offset, dtype=pose.dtype)
        scene.cube.write_root_pose_to_sim(pose)
        scene.cube.write_root_velocity_to_sim(torch.zeros_like(scene.cube.data.default_root_state[:, 7:]))
        scene.cube.reset()
        for _ in range(15):
            scene.step(scene.robot.data.default_joint_pos, render=False)
        for _ in range(8):
            scene.sim.render()
        self.tick = 0
        self.decision_tick = 0
        self.random_chunk = None
        self.rows = []
        capture = self.capture_full_episode or self.first_hold[self.split] is None
        self.frames = [] if self.capture_video and capture else None
        self.streak = self.longest = self.cube_contacts = self.wall_contacts = 0
        self.peak_cube_rise = 0.
        self.peak_supported_slide = 0.
        self.min_grasp_distance = float("inf")
        self.closest_tick = 0
        self.hold_reward_ticks = 0
        self.qualifying_unsupported_decisions = 0
        self.hold_reward_decisions = 0
        self.decision_has_unsupported_tick = False
        self.decision_has_hold_tick = False
        self.bilateral_grip_ticks = 0
        self.total_shaping_reward = 0.
        self.previous_action = None
        self.total_command_change_penalty = 0.
        self.initial_height = float(scene.cube.data.root_pos_w[0, 2])
        if self.online_recording is not None:
            episode = self.eval_index if self.active_evaluation else self.train_index
            self.online_recording.start(self.split, episode, self.eval_step, self.eval_serial, self.training_steps)
        obs = self.observe(reset=True)
        self.rows.append(dict(self.scoring_row(), joint_pos=self.q.tolist()))
        self.start_distance = self.grasp_distance(self.rows[0])
        self.previous_distance = self.start_distance
        if self.reward_mode == "decision-pickup":
            self.pickup_reward = DecisionPickupReward(
                self.rows[0]["cube_pos_m"], self.start_distance, self.reward_discount ** self.control_repeat)
        return obs

    @property
    def split(self):
        return "eval" if self.active_evaluation else "train"

    def scoring_row(self):
        from isaaclab.utils.math import quat_apply_inverse

        scene = self.scene
        arm = scene.robot.data
        i = scene.hand_index
        pos = scene.cube.data.root_pos_w
        relative = quat_apply_inverse(arm.body_quat_w[:, i], pos - arm.body_pos_w[:, i])[0]
        return dict(cube_pos_m=pos[0].tolist(), cube_pos_in_hand_m=relative.tolist(),
                    contact_substeps=list(scene.contact_substeps))

    @staticmethod
    def grasp_distance(row):
        return float(np.linalg.norm(np.asarray(row["cube_pos_in_hand_m"]) - [0., 0., .103]))

    def step(self, action):
        self.decision_tick += 1
        if not self.active_evaluation:
            self.training_steps += 1
        penalty = 0.
        if self.command_change_cost:
            if self.previous_action is not None:
                penalty = self.command_change_cost * (action - self.previous_action).square().mean().item()
                self.total_command_change_penalty += penalty
            self.previous_action = action.detach().clone()
        total = 0.
        for repeat in range(self.control_repeat):
            sample_history = repeat + 1 == self.control_repeat
            obs, reward, done, info = self.control_tick(action, sample_history=sample_history)
            total += reward
        assert obs is not None
        reward = torch.tensor(total - penalty, dtype=torch.float32)
        if self.online_recording is not None:
            self.online_recording.transition(action, reward, done, self.training_steps,
                                             self.tick - self.control_repeat + 1, self.tick)
            if done:
                self.online_recording.finish(self.rows, self.episode_summary())
        return obs, reward, done, info

    def control_tick(self, action, *, sample_history):
        assert action.shape == (self.action_dim,) and torch.isfinite(action).all()
        q = self.q
        arm_target = (q[:7] + DELTA_LIMIT * action[:7]).clamp(self.scene_limits[:, 0], self.scene_limits[:, 1])
        finger_target = FINGER_LIMIT * (action[7:] + 1) / 2
        target = torch.cat((arm_target, finger_target.expand(2)))
        self.scene.step(target[None], render=False)
        self.tick += 1
        obs = self.observe(sample_history=sample_history)
        row = self.scoring_row()
        row["joint_pos"] = self.q.tolist()
        row["target"] = target.tolist()
        row["action"] = action.tolist()
        self.rows.append(row)
        mask = row["contact_substeps"]
        self.cube_contacts += any(value & 4 for value in mask)
        self.wall_contacts += any(value & 2 for value in mask)
        rise = row["cube_pos_m"][2] - self.initial_height
        self.peak_cube_rise = max(rise, self.peak_cube_rise)
        distance = self.grasp_distance(row)
        if distance < self.min_grasp_distance:
            self.min_grasp_distance = distance
            self.closest_tick = self.tick
        near = distance <= .045
        held = all(value & 4 and not value & 25 for value in mask)
        held = held and rise > .005 and near
        self.streak = self.streak + 1 if held else 0
        self.longest = max(self.streak, self.longest)
        hold = self.streak >= 90
        self.hold_reward_ticks += int(hold)
        self.decision_has_unsupported_tick |= held
        self.decision_has_hold_tick |= hold
        if sample_history:
            self.qualifying_unsupported_decisions += int(self.decision_has_unsupported_tick)
            self.hold_reward_decisions += int(self.decision_has_hold_tick)
            self.decision_has_unsupported_tick = self.decision_has_hold_tick = False
        shaping = 0.
        if self.reward_mode not in ("hold", "decision-pickup"):
            shaping = .5 * np.exp(-distance / .14)
        if self.reward_mode not in ("hold", "approach", "decision-pickup"):
            shaping += 20. * (self.previous_distance - self.reward_discount * distance)
        if self.reward_mode == "decision-pickup" and sample_history:
            progress, lift = self.pickup_reward.transition(row["cube_pos_m"], distance, self.longest)
            shaping = progress + lift
            row.update(decision_progress_reward=progress, decision_unsupported_hold_credit=lift)
        if self.reward_mode == "grasp-progress":
            hand_quat = self.scene.robot.data.body_quat_w[0, self.scene.hand_index].tolist()
            # Downward alignment of the hand's local approach axis.
            down = float(np.clip(2 * (hand_quat[1]**2 + hand_quat[2]**2) - 1, 0, 1))
            finger_open = np.clip(np.asarray(row["joint_pos"][7:]) / FINGER_LIMIT, 0, 1)
            contact = all(value & 4 for value in mask)
            closure_region = np.exp(-(distance / .025)**2)
            pregrasp = .24 * np.exp(-distance / .09) * down**2 * finger_open.min() * (1 - closure_region)
            enclosure = self.enclosure_weight * closure_region * down**2 * (1 - finger_open.max())
            grip = .20 * closure_region * contact
            lift = .80 * float(held) * np.clip(rise / .12, 0, 1)
            shaping += pregrasp + enclosure + grip + lift
            row.update(gripper_down_alignment=down, pregrasp_reward=float(pregrasp),
                       enclosure_reward=float(enclosure), grip_reward=float(grip), lift_reward=float(lift))
        finger_log = self.scene.contact_log
        if finger_log is not None and finger_log.record_fingers:
            finger_contacts = list(self.scene.finger_contact_substeps)
            assert len(finger_contacts) == len(mask)
            bilateral_grip = all(value == 3 for value in finger_contacts)
            self.bilateral_grip_ticks += int(bilateral_grip)
            row["finger_contact_substeps"] = finger_contacts
            if self.reward_mode == "pickup-progress":
                shaping += .5 * bilateral_grip + .9 * held
        if self.reward_mode == "opposition-progress":
            opposition = list(self.scene.finger_opposition_substeps)
            assert len(opposition) == len(mask)
            shaping += min(opposition) + .9 * held
            row["finger_opposition_substeps"] = opposition
        if any(value & 8 for value in mask):
            supported_slide = math.dist(self.rows[0]["cube_pos_m"][:2], row["cube_pos_m"][:2])
            self.peak_supported_slide = max(self.peak_supported_slide, supported_slide)
            shaping -= self.supported_slide_cost * min(supported_slide / .05, 1.)
        shaping += self.early_hold_reward * held
        self.previous_distance = distance
        self.total_shaping_reward += shaping
        row.update(grasp_distance_m=distance, approach_reward=float(shaping), hold_reward=bool(hold))
        if hold and self.first_hold[self.split] is None:
            self.record_first_hold()
        done = self.tick == self.episode_ticks
        if done:
            reference = hold_reward(self.rows)
            assert bool(reference.any()) == (self.longest >= 90)
            assert int(reference.sum()) == self.hold_reward_ticks and bool(reference[-1]) == hold
            append_json(self.directory / "episodes.jsonl", self.episode_summary())
            if self.reward_mode != "hold" and self.min_grasp_distance < self.best_distance_m[self.split] - .005:
                self.best_distance_m[self.split] = self.min_grasp_distance
                self.save_closest_episode()
            if self.capture_full_episode:
                trace = self.directory / f"layout-{self.eval_index:02d}.jsonl"
                trace.write_text("".join(json.dumps(row) + "\n" for row in self.rows))
                self.write_video(self.directory / f"layout-{self.eval_index:02d}.mp4", fps="30")
        return obs, float(hold) + shaping, done, {
            "success": self.longest >= 90, "terminated": torch.tensor(False)}

    def episode_summary(self):
        return dict(split=self.split, training_steps=self.training_steps, eval_step=self.eval_step,
                    episode=self.train_index if not self.active_evaluation else self.eval_index,
                    evaluation_round=self.eval_serial if self.active_evaluation else None,
                    episode_tick=self.tick, episode_decisions=self.decision_tick,
                    cube_offset_xy_m=self.offset.tolist(),
                    longest_unsupported_hold_ticks=self.longest, cube_contact_ticks=self.cube_contacts,
                    gripper_divider_contact_ticks=self.wall_contacts, peak_cube_rise_mm=1000*self.peak_cube_rise,
                    peak_table_supported_slide_mm=1000*self.peak_supported_slide,
                    bilateral_grip_ticks=self.bilateral_grip_ticks if self.scene.contact_log and
                    self.scene.contact_log.record_fingers else None,
                    hold=self.longest >= 90, start_distance_mm=1000*self.start_distance,
                    min_grasp_distance_mm=1000*self.min_grasp_distance, closest_tick=self.closest_tick,
                    hold_reward_ticks=self.hold_reward_ticks, shaping_reward=float(self.total_shaping_reward),
                    qualifying_unsupported_decisions=self.qualifying_unsupported_decisions,
                    hold_reward_decisions=self.hold_reward_decisions,
                    command_change_penalty=self.total_command_change_penalty)

    def save_closest_episode(self):
        prefix = f"closest-{self.split}"
        write_json(self.directory / f"{prefix}.json", self.episode_summary())
        (self.directory / f"{prefix}-trace.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows))

    def record_first_hold(self):
        receipt = self.episode_summary()
        self.first_hold[self.split] = receipt
        write_json(self.directory / f"first-{self.split}-hold.json", receipt)
        (self.directory / f"first-{self.split}-hold-trace.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in self.rows))
        print("FIRST_HOLD", json.dumps(receipt), flush=True)
        if self.buffer_callback is not None:
            self.buffer_callback(self.split)
        if self.frames is not None and not self.capture_full_episode:
            fps = "30" if self.active_evaluation else f"30/{self.control_repeat}"
            self.write_video(self.directory / f"first-{self.split}-hold.mp4", fps=fps)
            self.frames = None

    def write_video(self, path, *, fps):
        height, width, _ = self.frames[0].shape
        cmd = ["ffmpeg", "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
               f"{width}x{height}", "-framerate", fps, "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2",
               "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer:
            for frame in self.frames:
                writer.stdin.write(frame.tobytes())
            writer.stdin.close()
            if writer.wait():
                raise RuntimeError(f"Could not encode {path}")


class Logger:
    def __init__(self, directory, agent):
        self.directory, self.agent = directory, agent

    def log(self, metrics, category):
        record = {"category": category}
        record.update({key: value.item() if isinstance(value, (np.generic, torch.Tensor)) else value
                       for key, value in metrics.items()})
        if "episode_length" in record:
            length = record["episode_length"]
            record["episode_length_unit"] = "replay_rows" if category == "train" else "decisions"
            record["episode_decisions"] = length - 1 if category == "train" else length
            if category == "train":
                record["episode_replay_rows"] = length
        append_json(self.directory / "metrics.jsonl", record)
        print(json.dumps(record), flush=True)
        if category == "eval" and metrics["step"] > 0:
            self.agent.save(str(self.directory / f"step-{metrics['step']:07}.pt"))

    def finish(self, agent):
        agent.save(str(self.directory / "final.pt"))


def run(args):
    from sim.scene import CarryScene
    from .rerender_pilot import apply_rig

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    episode_decisions = args.episode_ticks // args.control_repeat
    action_dim = 8 if args.gripper_action == "width" else 9
    agent, replay = upstream_agent(args.decisions - 1, args.batch, args.decisions + episode_decisions,
                                   episode_decisions, native_pixels=True, action_dim=action_dim)
    from trainer.online_trainer import OnlineTrainer

    cfg = agent.cfg
    cfg.seed_steps = max(1000, 5 * episode_decisions)
    cfg.eval_freq = args.eval_freq
    cfg.eval_episodes = args.eval_episodes
    cfg.save_video = False
    initial = hashlib.sha256()
    for param in agent.model.parameters():
        initial.update(param.detach().cpu().numpy().tobytes())
    workspace_profile = getattr(args, "workspace_profile", "front_oblique")
    scene = CarryScene(record_contacts=True, workspace_profile=workspace_profile)
    if workspace_profile == "front_oblique":
        apply_rig(scene)
    args.reward_discount = float(agent.discount) ** (1 / args.control_repeat)
    if getattr(args, "record_online", False):
        from .tdmpc2_online_recording import OnlineRecording

        args.online_recording = OnlineRecording(args.output, cfg.seed_steps, args.control_repeat)
    env = PandaPixels(scene, args)

    class PandaOnlineTrainer(OnlineTrainer):
        def eval(self):
            with self.env.evaluation(self._step):
                return super().eval()

    trainer = PandaOnlineTrainer(cfg, env, agent, replay, Logger(args.output, agent))
    env.buffer_callback = lambda split: agent.save(str(args.output / f"first-{split}-hold.pt"))

    original_update = agent.update
    update_count = 0
    def record_update(buffer):
        nonlocal update_count
        losses = original_update(buffer)
        update_count += 1
        if update_count == 1 or update_count % 1000 == 0:
            fields = {key: float(value) for key, value in losses.items()}
            assert all(np.isfinite(v) for v in fields.values())
            append_json(args.output / "updates.jsonl", dict(update=update_count, training_steps=env.training_steps,
                                                            episodes_in_replay=buffer.num_eps, **fields))
        return losses

    agent.update = record_update
    write_json(args.output / "protocol.json", dict(upstream_commit=REVISION, trainer="upstream OnlineTrainer",
        pretrained_weights=None, initial_weight_sha256=initial.hexdigest(), seed=args.seed,
        training_decisions=args.decisions, warmup_seed_rule=cfg.seed_steps,
        warmup_repeat=args.warmup_repeat, batch=args.batch,
        episode_ticks=args.episode_ticks, episode_decisions=episode_decisions, control_repeat=args.control_repeat,
        eval_interval=args.eval_freq, fps=30, max_replay_rows=replay.capacity,
        replay_rows_per_complete_episode=episode_decisions + 1,
        eval_cube_offsets_xy_m=env.evaluation_layouts.tolist(), training_cube_offsets_xy_m=[-.03, .03],
        observation=f"three 64×64 {env.camera} RGB frames", camera=env.camera, workspace_profile=workspace_profile,
        action_dim=env.action_dim, gripper_action=env.gripper_action,
        action="seven normalized arm increments and symmetric gripper width" if env.action_dim == 8 else
        "seven normalized arm increments and separate finger positions",
        hold_score="1 for each tick starting at 90 consecutive qualifying unsupported-hold ticks",
        reward_mode=args.reward, approach_reward=".5 * exp(-grasp_distance_m / .14)"
        if args.reward not in ("hold", "decision-pickup") else None,
        potential_progress="20 * (previous_distance_m - discount * distance_m)"
        if args.reward not in ("hold", "approach", "decision-pickup") else None,
        decision_pickup_shaping=PICKUP_REWARD_SPEC if args.reward == "decision-pickup" else None,
        grasp_reward="open-and-aligned pregrasp, local enclosure, actual contact and unsupported lift"
        if args.reward == "grasp-progress" else None,
        enclosure_weight=args.enclosure_weight if args.reward == "grasp-progress" else None,
        pickup_reward="0.5 for bilateral finger contact, 0.9 for immediate unsupported hold"
        if args.reward == "pickup-progress" else None,
        opposition_reward="minimum substep opposition of contact points about the cube center plus 0.9 for unsupported hold"
        if args.reward == "opposition-progress" else None,
        supported_slide_cost=args.supported_slide_cost,
        early_hold_reward=args.early_hold_reward,
        command_change_cost=args.command_change_cost,
        record_online=getattr(args, "record_online", False),
        smoke=args.smoke))
    trainer.train()
    observed_updates = update_count
    # Explicit final evaluation at the predeclared training budget.
    with env.evaluation(env.training_steps):
        metrics = OnlineTrainer.eval(trainer)
    trainer.logger.log(dict(metrics, step=env.training_steps), "final_eval")
    assert update_count == observed_updates and env.training_steps == args.decisions
    write_json(args.output / "complete.json", dict(training_steps=env.training_steps, updates=update_count,
        replay_episodes=replay.num_eps, first_hold=env.first_hold,
        final_hold_rate=float(metrics["episode_success"]), final_checkpoint_sha256=hashlib.sha256(
            (args.output / "final.pt").read_bytes()).hexdigest()))


def evaluate_frozen(args):
    from sim.scene import CarryScene
    from .rerender_pilot import apply_rig

    checkpoint = args.checkpoint.resolve()
    training_protocol = json.loads((checkpoint.parent / "protocol.json").read_text())
    if training_protocol["upstream_commit"] != REVISION:
        raise RuntimeError("Checkpoint was trained with a different upstream revision")
    args.episode_ticks = training_protocol["episode_ticks"]
    args.control_repeat = training_protocol.get("control_repeat", 1)
    args.gripper_action = training_protocol.get("gripper_action", "individual")
    args.camera = training_protocol.get("camera", "workspace")
    episode_decisions = args.episode_ticks // args.control_repeat
    args.reward = "hold"
    args.supported_slide_cost = 0.
    args.early_hold_reward = 0.
    args.command_change_cost = 0.
    args.capture_full_episode = not args.smoke
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    agent, _ = upstream_agent(1, training_protocol["batch"], 1, episode_decisions, native_pixels=True,
                              action_dim=training_protocol.get("action_dim", 9))
    agent.load(str(checkpoint))
    agent.model.eval()
    workspace_profile = training_protocol.get("workspace_profile", "front_oblique")
    scene = CarryScene(record_contacts=True, workspace_profile=workspace_profile)
    scene.contact_log.record_fingers = True
    if workspace_profile == "front_oblique":
        apply_rig(scene)
    env = PandaPixels(scene, args)
    records = []
    with env.evaluation(0):
        for i in range(args.eval_episodes):
            torch.manual_seed(args.seed + i)
            obs = env.reset()
            for t in range(episode_decisions):
                torch.compiler.cudagraph_mark_step_begin()
                action = agent.act(obs, t0=t == 0, eval_mode=True)
                obs, _, done, _ = env.step(action)
            assert done
            records.append(env.episode_summary())
    write_json(args.output / "complete.json", dict(checkpoint=str(checkpoint), upstream_commit=REVISION,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(), evaluation_seed=args.seed,
        updates=0, successes=sum(row["hold"] for row in records), episodes=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--decisions", type=int, default=18000)
    parser.add_argument("--episode-ticks", type=int, default=600)
    parser.add_argument("--eval-episodes", type=int)
    parser.add_argument("--eval-freq", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--checkpoint", type=Path,
                        help="Evaluate a frozen checkpoint on independent home-reset layouts.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--record-online", action="store_true",
                        help="Save lossless workspace RGB and all online training and evaluation transitions.")
    parser.add_argument("--reward", choices=("hold", "approach", "approach-progress", "grasp-progress",
                                            "pickup-progress", "opposition-progress", "decision-pickup"),
                        default="hold")
    parser.add_argument("--warmup-repeat", type=int, default=1)
    parser.add_argument("--control-repeat", type=int, default=1)
    parser.add_argument("--gripper-action", choices=("individual", "width"), default="individual")
    parser.add_argument("--camera", choices=("workspace", "wrist"), default="workspace")
    parser.add_argument("--workspace-profile", choices=("front_oblique", "pickup_close"), default="front_oblique")
    parser.add_argument("--supported-slide-cost", type=float, default=0.)
    parser.add_argument("--enclosure-weight", type=float, default=.28)
    parser.add_argument("--early-hold-reward", type=float, default=0.)
    parser.add_argument("--command-change-cost", type=float, default=0.,
                        help="Weight of the mean squared normalized action change per decision.")
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 2026120707 if args.checkpoint else 1723
    if args.eval_episodes is None:
        args.eval_episodes = 8 if args.checkpoint else 3
    if args.warmup_repeat < 1:
        parser.error("--warmup-repeat must be positive")
    if not math.isfinite(args.supported_slide_cost) or args.supported_slide_cost < 0:
        parser.error("--supported-slide-cost must be finite and nonnegative")
    if not math.isfinite(args.enclosure_weight) or args.enclosure_weight < 0:
        parser.error("--enclosure-weight must be finite and nonnegative")
    if not math.isfinite(args.early_hold_reward) or args.early_hold_reward < 0:
        parser.error("--early-hold-reward must be finite and nonnegative")
    if not math.isfinite(args.command_change_cost) or args.command_change_cost < 0:
        parser.error("--command-change-cost must be finite and nonnegative")
    if args.control_repeat < 1 or args.episode_ticks % args.control_repeat:
        parser.error("--control-repeat must be a positive divisor of --episode-ticks")
    if args.reward == "decision-pickup" and (args.supported_slide_cost or args.early_hold_reward or
                                             args.command_change_cost):
        parser.error("--reward decision-pickup uses a fixed shaping contract without optional additions")
    if args.record_online and (args.checkpoint or args.camera != "workspace"):
        parser.error("--record-online is available for online workspace-camera training.")
    if not args.checkpoint and args.decisions <= max(1000, 5 * args.episode_ticks // args.control_repeat):
        parser.error("The online run must extend beyond the upstream random warmup.")
    args.output.mkdir(parents=True, exist_ok=False)
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false").app
    try:
        if args.checkpoint:
            evaluate_frozen(args)
        else:
            run(args)
    except BaseException:
        import os
        import sys
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
