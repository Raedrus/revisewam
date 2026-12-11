"""Record the frozen stock planner and explicitly matched finger-only scores."""

import argparse
from collections import Counter
import hashlib
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .tdmpc2_panda_online import PandaPixels, write_json
from .tdmpc2_train import ROOT, REVISION, upstream_agent


ARCHIVE = ROOT / "outputs/tdmpc2-native-archive/native-online-reward-v1"
BASELINE = ARCHIVE / "grasp-progress-repeat3-recorded-1723"
DIAGNOSTIC_SEED = 2026120739


def finger_mm(actions):
    return (.04 * (actions[..., -2:] + 1) / 2) * 1000


class PlannerCapture:
    def __init__(self, agent):
        self.agent = agent
        self.plan_code = inspect.unwrap(agent._plan).__code__
        self.value_code = inspect.unwrap(agent._estimate_value).__code__
        assert not agent.cfg.compile and not agent.cfg.multitask and not agent.cfg.episodic

    def record_value(self, frame, event, returned):
        if frame.f_code != self.value_code:
            return
        if event == "call":
            self.value_rng = torch.cuda.get_rng_state(self.agent.device)
        elif event == "return":
            local = frame.f_locals
            self.reward = local["G"].detach()
            self.value = returned.detach()
            self.bank = local["actions"].detach()

    def trace(self, frame, event, returned):
        self.record_value(frame, event, returned)
        if frame.f_code == self.plan_code and event == "return":
            local = frame.f_locals
            self.encoded = local["z"].detach()
            self.elites = local["elite_idxs"].detach()
            self.probability = local["score"].detach().flatten()
            self.chosen = int(local["rand_idx"])
            self.scores = local["value"].detach().flatten()
            assert torch.equal(self.scores, self.value.flatten().nan_to_num(0))
            assert torch.equal(returned, self.bank[0, self.elites[self.chosen]])

    def act(self, observation, first):
        self.prev_mean = self.agent._prev_mean.cpu().clone()
        self.act_rng = torch.cuda.get_rng_state(self.agent.device)
        self.act_cpu_rng = torch.get_rng_state()
        assert sys.getprofile() is None
        sys.setprofile(self.trace)
        try:
            return self.agent.act(observation, t0=first, eval_mode=True)
        finally:
            sys.setprofile(None)

    def scale_score(self, actions):
        """Use the same sampler state and index layout, then restore control RNG."""
        rng = torch.cuda.get_rng_state(self.agent.device)
        try:
            torch.cuda.set_rng_state(self.value_rng, self.agent.device)
            assert sys.getprofile() is None
            sys.setprofile(self.score_trace)
            try:
                total = self.agent._estimate_value(self.encoded, actions, None)
            finally:
                sys.setprofile(None)
            return torch.cat((total, self.edited_reward, total - self.edited_reward), 1)
        finally:
            torch.cuda.set_rng_state(rng, self.agent.device)

    def score_trace(self, frame, event, returned):
        if frame.f_code == self.value_code and event == "return":
            self.edited_reward = frame.f_locals["G"].detach()

    def arrays(self):
        stock = torch.cat((self.value, self.reward, self.value - self.reward), 1)
        return (self.bank.cpu().numpy(), stock.cpu().numpy(), self.elites.cpu().numpy(),
                self.probability.cpu().numpy(), self.chosen)

    def counterfactuals(self, previous, preceding_change):
        bank, stock, elites, probabilities, chosen = self.arrays()
        chosen_bank = int(elites[chosen])
        change = finger_mm(bank[0]) - finger_mm(previous)
        reverses = (change * preceding_change < 0) & (abs(change) >= 10) & (abs(preceding_change) >= 10)
        trigger = reverses[chosen_bank]
        if not trigger.any():
            return None, None
        steady = (abs(change) <= 5).all(1)
        any_reversal = reverses.any(1)
        result = {}
        for label, mask in (("steady_both_5mm", steady), ("no_large_reversal", ~any_reversal),
                            ("large_reversal", any_reversal)):
            candidates = np.flatnonzero(mask)
            best = int(candidates[stock[candidates, 0].argmax()]) if len(candidates) else None
            result[label] = dict(candidates=int(mask.sum()), elites=int(mask[elites].sum()),
                selection_probability=float(probabilities[mask[elites]].sum()), best_bank_index=best,
                best_stock_score=stock[best].tolist() if best is not None else None)

        assert torch.allclose(self.scale_score(self.bank).cpu(), torch.from_numpy(stock), atol=1e-5, rtol=1e-6)
        pairs = []
        prior = torch.as_tensor(previous[-2:], device=self.bank.device)
        selected = self.bank[:, chosen_bank]
        for mode in ("hold_previous", "ramp_5mm"):
            # Change only the triggering fingers of the actual plan. Other
            # bank rows and the terminal policy's sampling state stay matched.
            edited = self.bank.clone()
            previous_fingers = prior
            for horizon in range(len(edited)):
                if mode == "hold_previous":
                    fingers = prior
                else:
                    fingers = previous_fingers + (selected[horizon, -2:] - previous_fingers).clamp(-.25, .25)
                edited[horizon, chosen_bank, -2:] = torch.where(
                    torch.as_tensor(trigger, device=edited.device), fingers, selected[horizon, -2:])
                previous_fingers = fingers
            np.testing.assert_array_equal(edited[..., :7].cpu().numpy(), bank[..., :7])
            edited_score = self.scale_score(edited)[chosen_bank].cpu().numpy()
            pairs.append(edited[:, chosen_bank].cpu().numpy())
            rank = 1 + int((stock[np.arange(len(stock)) != chosen_bank, 0] > edited_score[0]).sum())
            result[mode] = dict(score=edited_score.tolist(), stock_minus_edit=(stock[chosen_bank] - edited_score).tolist(),
                                hypothetical_bank_rank=rank)
        result.update(chosen_bank_index=chosen_bank, chosen_elite_rank=chosen + 1,
                      chosen_probability=float(probabilities[chosen]), chosen_score=stock[chosen_bank].tolist(),
                      selection_probability_chosen_used_reversal=float(probabilities[any_reversal[elites]].sum()),
                      chosen_gap_from_best=float(stock[elites[0], 0] - stock[chosen_bank, 0]),
                      trigger=trigger.tolist())
        auxiliary = dict(counterfactual_plans=np.stack(pairs), previous_mean=self.prev_mean.numpy(),
                         act_cuda_rng=self.act_rng.numpy(), act_cpu_rng=self.act_cpu_rng.numpy(),
                         estimate_cuda_rng=self.value_rng.numpy())
        return result, auxiliary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=BASELINE / "final.pt")
    parser.add_argument("--layouts", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, enable_cameras=True,
        kit_args="--/plugins/carb.tasking.plugin/threadCount=4 --/app/settings/persistent=false").app
    try:
        from sim.scene import CarryScene
        from .rerender_pilot import apply_rig

        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = True
        protocol = json.loads((args.checkpoint.parent / "protocol.json").read_text())
        old = json.loads((BASELINE / "held-out-eight/complete.json").read_text())
        checkpoint_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        assert protocol["upstream_commit"] == REVISION and checkpoint_sha == old["checkpoint_sha256"]
        agent, _ = upstream_agent(1, protocol["batch"], 1, 200, native_pixels=True)
        agent.load(str(args.checkpoint))
        agent.model.eval()
        planner = PlannerCapture(agent)
        assert (agent.cfg.num_samples, agent.cfg.num_elites, agent.cfg.horizon) == (512, 64, 3)
        scene = CarryScene(record_contacts=True)
        scene.contact_log.record_fingers = True
        apply_rig(scene)
        args.seed, args.eval_episodes, args.smoke = DIAGNOSTIC_SEED, args.layouts, False
        args.episode_ticks, args.control_repeat = 600, 3
        args.capture_full_episode = True
        env = PandaPixels(scene, args)
        # Keep the historical dual-camera/30 Hz rendering cadence. There is no
        # need to encode lossy video after recording the model inputs directly.
        env.write_video = lambda path, *, fps: None
        counts = Counter()
        notes = []
        with env.evaluation(0):
            for episode in range(args.layouts):
                directory = args.output / f"layout-{episode+1:02d}"
                directory.mkdir()
                torch.manual_seed(args.seed + episode)
                observation = env.reset()
                assert np.array_equal(env.offset, old["episodes"][episode]["cube_offset_xy_m"])
                first_contact = None
                actions = []
                all_obs, all_banks, all_scores, all_elites, all_probabilities, all_selected = [], [], [], [], [], []
                events = []
                for t in range(200):
                    torch.compiler.cudagraph_mark_step_begin()
                    action = planner.act(observation, t == 0)
                    bank, stock, elites, probabilities, chosen = planner.arrays()
                    all_obs.append(observation.numpy())
                    all_banks.append(bank)
                    all_scores.append(stock)
                    all_elites.append(elites)
                    all_probabilities.append(probabilities)
                    all_selected.append(elites[chosen])
                    new_observation, _, done, _ = env.step(action)
                    for tick in range(env.tick - 2, env.tick + 1):
                        if first_contact is None and any(value & 6 for value in env.rows[tick]["contact_substeps"]):
                            first_contact = tick
                    if first_contact is None:
                        counts["fully_precontact_decisions"] += 1
                        if len(actions) >= 2:
                            prior_change = finger_mm(actions[-1]) - finger_mm(actions[-2])
                            event, auxiliary = planner.counterfactuals(actions[-1], prior_change)
                            if event is not None:
                                event.update(decision=t + 1, previous_target_mm=finger_mm(actions[-1]).tolist(),
                                             prior_change_mm=prior_change.tolist())
                                events.append(event)
                                np.savez_compressed(directory / f"reversal-{t+1:03d}.npz", **auxiliary)
                    observation = new_observation
                    actions.append(action.numpy())
                assert done
                np.savez_compressed(directory / "plans.npz", observation=all_obs, bank=all_banks,
                    score=all_scores, elites=all_elites, probability=all_probabilities,
                    selected_bank_index=all_selected, executed_action=actions)
                (directory / "scoring.jsonl").write_text("".join(json.dumps(row) + "\n" for row in env.rows))
                write_json(directory / "reversals.json", events)
                old_rows = [json.loads(row) for row in (BASELINE / "held-out-eight" /
                            f"layout-{episode+1:02d}.jsonl").read_text().splitlines()]
                prior_actions = np.array([row["action"] for row in old_rows[1::3]], dtype=np.float32)
                equal = (np.asarray(actions) == prior_actions).all(1)
                notes.append(dict(**env.episode_summary(), first_contact_tick=first_contact,
                                  reversal_decisions=len(events), exact_archived_actions=int(equal.sum()),
                                  exact_archived_prefix=int(next((i for i, same in enumerate(equal) if not same), 200))))
                for event in events:
                    counts["reversal_decisions"] += 1
                    counts["finger_reversals"] += sum(event["trigger"])
                    for label in ("steady_both_5mm", "no_large_reversal"):
                        counts[f"{label}_available"] += event[label]["candidates"] > 0
                        counts[f"{label}_in_elites"] += event[label]["elites"] > 0
                        best = event[label]["best_stock_score"]
                        counts[f"{label}_best_outscores_selected"] += best is not None and best[0] > event["chosen_score"][0]
                    for label in ("hold_previous", "ramp_5mm"):
                        counts[f"{label}_outscores_selected"] += event[label]["stock_minus_edit"][0] < 0
                        counts[f"{label}_in_top64"] += event[label]["hypothetical_bank_rank"] <= 64
                print(f"layout {episode+1} complete: {len(events)} reversals, {int(equal.sum())} exact actions", flush=True)
                write_json(args.output / "summary.json", dict(checkpoint=str(args.checkpoint), checkpoint_sha256=checkpoint_sha,
                    upstream_commit=REVISION, evaluation_seed=DIAGNOSTIC_SEED, updates=0,
                    render_cadence="stock held-out dual-camera 30 Hz; stack at 10 Hz",
                    score_columns=["full_score", "discounted_predicted_rewards", "discounted_terminal_Q"],
                    episodes=notes, counts=dict(counts), independent_layouts=args.layouts))
        assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == checkpoint_sha
    except BaseException:
        import os
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    app.close(wait_for_replicator=False, skip_cleanup=True)


if __name__ == "__main__":
    main()
