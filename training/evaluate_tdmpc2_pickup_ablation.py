"""Evaluate native frozen checkpoints with matched seeds and raw scoring."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .tdmpc2_panda_online import PandaPixels, write_json
from .tdmpc2_pickup_ablation import CONDITIONS, PANELS, SEEDS, checked_run, gpu_receipt, panel_offsets, read, sha
from .tdmpc2_train import REVISION, hold_reward, upstream_agent


def reversal_count(rows):
    active = rows[1:]
    masks = np.asarray([row["contact_substeps"] for row in active]).reshape(-1, 3, 4)
    first = np.flatnonzero(np.any((masks.reshape(-1, 4) & 6) != 0, axis=1))
    before = ~np.maximum.accumulate(np.any((masks & 6) != 0, axis=(1, 2)))
    targets = 1000 * np.asarray([row["target"][-2:] for row in active[::3]])
    changes = np.diff(targets, axis=0)
    jumps = (abs(changes) >= 10) & before[1:, None]
    reverses = (changes[:-1] * changes[1:] < 0) & jumps[:-1] & jumps[1:]
    events = np.flatnonzero(reverses.any(1)) + 3
    return dict(first_cube_or_divider_contact_tick=int(first[0]+1) if len(first) else None,
        fully_precontact_decisions=int(before.sum()), large_reversal_decisions=len(events),
        large_reversal_fingers=int(reverses.sum()), reversal_decision_indices=events.tolist())


def discounted_returns(rewards, gamma, *, end=0.):
    outcomes = np.empty(len(rewards), dtype=np.float64)
    carry = end
    for index in range(len(rewards) - 1, -1, -1):
        carry = rewards[index] + gamma * carry
        outcomes[index] = carry
    return outcomes


def critic_stats(q_all, estimated_reward, rewards, release_q, gamma):
    mean_q = np.mean(q_all, axis=1, dtype=np.float64)
    realized = discounted_returns(rewards, gamma)
    bootstrap = discounted_returns(rewards, gamma, end=release_q)
    native_td10 = np.sum(np.lib.stride_tricks.sliding_window_view(rewards, 10) * gamma ** np.arange(10),
                         axis=1)[:-1] + gamma ** 10 * mean_q[10:]
    stats = dict(q_at_reset=float(mean_q[0]), realized_reward_return_at_reset=float(realized[0]),
        initial_q_minus_realized_return=float(mean_q[0] - realized[0]),
        initial_q_minus_bootstrapped_return=float(mean_q[0] - bootstrap[0]),
        end_boundary_q=float(release_q), signed_bias_over_decisions=float(np.mean(mean_q - realized)),
        rmse_over_decisions=float(np.sqrt(np.mean((mean_q - realized) ** 2))),
        signed_bootstrapped_bias_over_decisions=float(np.mean(mean_q - bootstrap)),
        bootstrapped_rmse_over_decisions=float(np.sqrt(np.mean((mean_q - bootstrap) ** 2))),
        td10_signed_bias=float(np.mean(mean_q[:-10] - native_td10)),
        td10_rmse=float(np.sqrt(np.mean((mean_q[:-10] - native_td10) ** 2))),
        one_step_reward_mae=float(np.mean(abs(estimated_reward - rewards))))
    return stats, dict(realized_reward_returns=realized, bootstrapped_reward_returns=bootstrap, td10=native_td10)


def evaluate(study, panel, train_seed, condition, *, preview=False):
    from common import math as model_math
    from sim.scene import CarryScene

    source = checked_run(study, train_seed, condition)
    protocol, checkpoint = read(source / "protocol.json"), source / "final.pt"
    checkpoint_sha = sha(checkpoint)
    seed, count = PANELS[panel]
    args = SimpleNamespace(output=study / "evaluation" / panel / f"{train_seed}-{condition}",
        eval_episodes=count, episode_ticks=600, seed=seed, control_repeat=3,
        camera="workspace", gripper_action="individual", reward=protocol["reward_mode"],
        enclosure_weight=protocol["enclosure_weight"] or .28, supported_slide_cost=protocol["supported_slide_cost"],
        early_hold_reward=protocol["early_hold_reward"], command_change_cost=protocol["command_change_cost"],
        smoke=True, full_eval_observation_cadence=True)
    if preview:
        args.output = study / "evaluation-smoke"
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    agent, _ = upstream_agent(1, protocol["batch"], 1, 200, native_pixels=True)
    agent.load(str(checkpoint))
    agent.model.eval()
    args.reward_discount = float(agent.discount) ** (1 / args.control_repeat)
    scene = CarryScene(record_contacts=True, workspace_profile="front_oblique")
    scene.contact_log.record_fingers = True
    env = PandaPixels(scene, args)
    episodes = []
    planner_latent = None

    def cache_latent(module, inputs, output):
        nonlocal planner_latent
        planner_latent = output.detach()

    handle = agent.model._encoder["rgb"].register_forward_hook(cache_latent)
    try:
        with env.evaluation(0), torch.no_grad():
            for layout in range(1 if preview else count):
                torch.manual_seed(seed + layout)
                observation = env.reset()
                np.testing.assert_array_equal(env.offset, panel_offsets(panel)[layout])
                input_history = [observation.numpy()]
                q_predictions, reward_predictions, realized_rewards = [], [], []
                for decision in range(200):
                    planner_latent = None
                    torch.compiler.cudagraph_mark_step_begin()
                    action = agent.act(observation, t0=decision == 0, eval_mode=True)
                    assert planner_latent is not None
                    a = action.to(agent.device).unsqueeze(0)
                    q = model_math.two_hot_inv(agent.model.Q(planner_latent, a, None, return_type="all"), agent.cfg)
                    predicted = model_math.two_hot_inv(agent.model.reward(planner_latent, a, None), agent.cfg)
                    q_predictions.append(q.flatten().cpu().numpy())
                    reward_predictions.append(float(predicted))
                    observation, reward, done, _ = env.step(action)
                    realized_rewards.append(float(reward))
                    input_history.append(observation.numpy())
                assert done
                z_end = agent.model.encode(observation.to(agent.device).unsqueeze(0), None)
                _, end = agent.model.pi(z_end, None)
                end_q = model_math.two_hot_inv(agent.model.Q(z_end, end["mean"], None, return_type="all"), agent.cfg)
                q_all = np.array(q_predictions)
                estimated_reward, rewards = np.array(reward_predictions), np.array(realized_rewards)
                assert q_all.shape == (200, 5) and np.isfinite(q_all).all() and np.isfinite(estimated_reward).all()
                stats, arrays = critic_stats(q_all, estimated_reward, rewards, float(torch.mean(end_q)), float(agent.discount))
                path = args.output / f"layout-{layout + 1:02d}"
                path.mkdir()
                np.savez_compressed(path / "decision-trace.npz", model_rgb=np.asarray(input_history),
                    critics=q_all, one_step_reward_predictions=estimated_reward, rewards=rewards, **arrays)
                with (path / "scoring.jsonl").open("w") as stream:
                    for row in env.rows:
                        stream.write(json.dumps(row) + "\n")
                independently_scored = hold_reward(env.rows)
                assert int(independently_scored.sum()) == env.hold_reward_ticks
                summary = dict(**env.episode_summary(), **reversal_count(env.rows), critic=stats, planner_seed=seed + layout)
                episodes.append(summary)
                write_json(path / "score.json", summary)
                print(f"layout {layout + 1}: hold {summary['hold']}, reversals {summary['large_reversal_decisions']}", flush=True)
    finally:
        handle.remove()
    assert sha(checkpoint) == checkpoint_sha
    write_json(args.output / "complete.json", dict(upstream_commit=REVISION, checkpoint=str(checkpoint),
        checkpoint_sha256=checkpoint_sha, training_seed=train_seed, condition=condition, train_reward=protocol["reward_mode"],
        calibration_target="Five-critic mean against own online training scalar reward. Final bootstrap uses the actor mean action.",
        decision_discount=float(agent.discount), camera="front_oblique", render="dual camera at 30 Hz with 10 Hz RGB stacks",
        panel=panel, updates=0, hold_successes=sum(row["hold"] for row in episodes), episodes=episodes, preview=preview))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--preview", action="store_true", help="Run the first development layout only for evaluation QA.")
    args = parser.parse_args()
    if args.preview and args.panel != "development":
        parser.error("--preview is for the development panel only")
    if args.panel == "final" and not (args.study / "development-report.json").is_file():
        raise RuntimeError("Complete and declare the development comparison before opening the final panel")
    out = args.study / "evaluation" / args.panel / f"{args.seed}-{args.condition}"
    if args.preview:
        out = args.study / "evaluation-smoke"
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "gpu-at-launch.json", gpu_receipt())
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false").app
    try:
        import sys
        from .tdmpc2_train import UPSTREAM

        sys.path.insert(0, str(UPSTREAM / "tdmpc2"))
        evaluate(args.study, args.panel, args.seed, args.condition, preview=args.preview)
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
