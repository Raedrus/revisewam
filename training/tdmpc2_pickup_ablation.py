"""Run the preregistered, matched native online pickup reward study."""

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .qualify_tdmpc2_pickup_planner import BASELINE, DIAGNOSTIC_SEED
from .tdmpc2_panda_online import write_json
from .tdmpc2_pickup_reward import PICKUP_REWARD_SPEC
from .tdmpc2_train import ROOT, REVISION


SEEDS = (1723, 1724, 1725)
CONDITIONS = {"stock": "grasp-progress", "decision-pickup": "decision-pickup"}
PANELS = {"development": (DIAGNOSTIC_SEED, 8), "final": (2026120819, 24)}
TRAINING_DECISIONS = 16000
CLOCK = dict(episode_ticks=600, control_repeat=3, episode_decisions=200)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel_offsets(panel):
    seed, count = PANELS[panel]
    return np.random.default_rng(seed + 3001).uniform(-.03, .03, size=(count, 2))


def seal(study):
    parent = study.parent
    stage1 = parent / "stage1-planner-stock-cadence/summary.json"
    stage2 = parent / "stage2-camera-matched/summary.json"
    stage3 = parent / "stage3-reward/summary.json"
    smoke = parent / "stage3-online-verification/summary.json"
    assert len(read(stage1)["episodes"]) == 8 and read(stage1)["updates"] == 0
    assert read(stage2)["qualified"] is False
    assert read(stage3)["reward_spec"] == PICKUP_REWARD_SPEC
    assert read(smoke)["complete"]["updates"] == 1199 and read(smoke)["decisions_verified"] == 1600
    final = {tuple(x) for x in panel_offsets("final")}
    excluded = {tuple(x) for x in panel_offsets("development")}
    for seed in SEEDS:
        excluded.update(map(tuple, np.random.default_rng(seed + 1009).uniform(-.03, .03, size=(80, 2))))
        excluded.update(map(tuple, np.random.default_rng(seed + 3001).uniform(-.03, .03, size=(3, 2))))
    assert len(final) == 24 and not (final & excluded)
    record = dict(upstream_commit=REVISION, conditions=CONDITIONS, seeds=list(SEEDS), camera="front_oblique",
        decision_pickup_shaping=PICKUP_REWARD_SPEC, training_decisions=TRAINING_DECISIONS, batch=256, **CLOCK,
        warmup=1000, evaluation_frequency=2000, periodic_development_layouts_each_seed=3,
        panels={panel: dict(seed=seed, layouts=count, offsets_sha256=hashlib.sha256(panel_offsets(panel).tobytes()).hexdigest(),
                           layout_rng_seed_offset=3001, planner_seed_rule="panel seed + zero-based layout index")
                for panel, (seed, count) in PANELS.items()},
        final_excluded_layouts=len(excluded), final_exact_offset_overlap=0, success_target_each_seed=20,
        reversal_relative_reduction_target_each_seed=.8, final_seed_and_checkpoint_rule="all three seeds; final weights only",
        original_stock_1723_checkpoint=str(BASELINE / "final.pt"), stock_1723_reference_sha256=sha(BASELINE / "final.pt"),
        gate_receipts={str(path): sha(path) for path in (stage1, stage2, stage3, smoke)})
    study.mkdir(parents=True, exist_ok=True)
    path = study / "sealed-protocol.json"
    if path.exists():
        assert read(path) == record
    else:
        write_json(path, record)
    return record


def validate_condition(run, seed, condition):
    protocol, receipt = read(run / "protocol.json"), read(run / "complete.json")
    assert protocol["upstream_commit"] == REVISION and protocol["trainer"] == "upstream OnlineTrainer"
    assert protocol["seed"] == seed and protocol["pretrained_weights"] is None
    assert protocol["training_decisions"] == receipt["training_steps"] == TRAINING_DECISIONS
    assert protocol["reward_mode"] == CONDITIONS[condition] and protocol["max_replay_rows"] == 16200
    assert protocol["camera"] == "workspace" and protocol.get("workspace_profile", "front_oblique") == "front_oblique"
    assert protocol["batch"] == 256 and receipt["updates"] == TRAINING_DECISIONS - 1
    assert protocol["action_dim"] == 9 and protocol["gripper_action"] == "individual"
    assert all(protocol[key] == value for key, value in CLOCK.items())
    assert protocol["warmup_seed_rule"] == 1000 and protocol["warmup_repeat"] == 1
    assert protocol["eval_interval"] == 2000 and receipt["replay_episodes"] == 79
    assert all(protocol[key] == 0 for key in ("supported_slide_cost", "early_hold_reward", "command_change_cost"))
    assert receipt["final_checkpoint_sha256"] == sha(run / "final.pt")
    if condition == "decision-pickup":
        assert protocol["decision_pickup_shaping"] == PICKUP_REWARD_SPEC
    return protocol, receipt


def checked_run(study, seed, condition):
    if (seed, condition) == (1723, "stock"):
        run = BASELINE
    else:
        selected = study / "training" / f"{seed}-{condition}" / "completed.json"
        run = Path(read(selected)["run"])
    validate_condition(run, seed, condition)
    return run


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock


def gpu_receipt():
    stats = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True).strip()
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader,nounits"], text=True).strip()
    if max(int(line.split(",")[-2]) for line in stats.splitlines()) < 10 * 1024:
        raise RuntimeError("Fewer than 10 GiB free on the local GPU")
    return dict(gpu=stats.splitlines(), compute_processes=processes.splitlines())


def train(study, seed, condition):
    seal(study)
    if (seed, condition) == (1723, "stock"):
        validate_condition(BASELINE, seed, condition)
        return
    directory = study / "training" / f"{seed}-{condition}"
    with run_lock(directory) as lock:
        selected = directory / "completed.json"
        if selected.exists():
            checked_run(study, seed, condition)
            return
        attempt = 1 + len(list(directory.glob("attempt-*.receipt.json")))
        log = directory / f"attempt-{attempt:02d}.log"
        receipt = directory / f"attempt-{attempt:02d}.receipt.json"
        run = directory / f"attempt-{attempt:02d}"
        gpu = gpu_receipt()
        command = [sys.executable, "-u", "-m", "training.tdmpc2_panda_online", str(run), "--seed", str(seed),
                   "--decisions", str(TRAINING_DECISIONS), "--batch", "256", "--reward", CONDITIONS[condition],
                   "--control-repeat", "3", "--eval-freq", "2000", "--eval-episodes", "3"]
        details = dict(run=str(run), log=str(log), command=command, gpu_at_launch=gpu)
        write_json(receipt, details)
        print(f"Launching {seed} {condition}, log {log}", flush=True)
        started = time.monotonic()
        with log.open("w") as stream:
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
        details.update(return_code=result.returncode, elapsed_seconds=time.monotonic() - started)
        write_json(receipt, details)
        result.check_returncode()
        _, complete = validate_condition(run, seed, condition)
        write_json(selected, dict(**details, complete=complete))


def trace_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def coverage(run):
    from .qualify_tdmpc2_pickup_reward import label_episode

    rows = [row for row in trace_rows(run / "episodes.jsonl") if row["split"] == "train"]
    assert len(rows) == 80 and all(row["episode_decisions"] == 200 for row in rows)
    for row in rows:
        if "hold_reward_decisions" in row:
            continue
        path = run / "recordings" / f"train-{row['episode']:04d}" / "scoring.jsonl"
        _, _, streak, _, sustained = label_episode(trace_rows(path))
        row["qualifying_unsupported_decisions"] = int((streak[1:].reshape(-1, 3) > 0).any(1).sum())
        row["hold_reward_decisions"] = int(sustained[1:].reshape(-1, 3).any(1).sum())
    replay = rows[:-1]
    pending = rows[-1]
    earliest = next((row["training_steps"] for row in replay if row["hold_reward_decisions"] > 0), None)
    return dict(online_train_episodes=len(rows), online_train_contact_episodes=sum(row["cube_contact_ticks"] > 0 for row in rows),
        online_train_contact_motor_ticks=sum(row["cube_contact_ticks"] for row in rows),
        online_train_unsupported_episodes=sum(row["qualifying_unsupported_decisions"] > 0 for row in rows),
        online_train_unsupported_decisions=sum(row["qualifying_unsupported_decisions"] for row in rows),
        online_train_hold_episodes=sum(row["hold"] for row in rows), replay_episodes=len(replay), replay_rows=len(replay) * 201,
        replay_decisions=len(replay) * 200, replay_unsupported_decisions=sum(row["qualifying_unsupported_decisions"] for row in replay),
        replay_hold_positive_decisions=sum(row["hold_reward_decisions"] for row in replay),
        replay_hold_positive_episodes=sum(row["hold"] for row in replay),
        first_hold_episode_available_after_training_steps=earliest,
        final_collected_episode_hold_omitted_from_replay=bool(pending["hold"]),
        final_collected_episode_inserted=False)


def reward_discovery(run):
    rows = [row for row in trace_rows(run / "episodes.jsonl") if row["split"] == "train"]
    longest = np.asarray([row["longest_unsupported_hold_ticks"] for row in rows])
    credit = np.interp(longest, [0, 2, 12, 90], [0, 0, 1, 3])
    zero = [row for row, value in zip(rows, credit) if value == 0.]
    unweighted = np.array([row["shaping_reward"] for row in zero])
    starts = np.array([row["start_distance_mm"] for row in zero]) / 1000
    reset_potential = 3 * (1 - np.clip(starts / .45, 0, 1))
    terminal_cap = 3 * .975**200
    return dict(early_credit_train_episodes=int((credit > 0).sum()), early_credit_train_total=float(credit.sum()),
        early_credit_inserted_episodes=int((credit[:-1] > 0).sum()), early_credit_inserted_total=float(credit[:-1].sum()),
        zero_early_credit_episodes=len(zero),
        zero_credit_undiscounted_shaping_range=[float(unweighted.min()), float(unweighted.max())] if len(zero) else None,
        zero_credit_discounted_shaping_bounds_from_reset_potential=[float(-reset_potential.max()),
            float(-reset_potential.min() + terminal_cap)] if len(zero) else None,
        zero_credit_discounted_terminal_contribution_cap=terminal_cap)


def evaluation_summary(study, panel, train_seed, condition):
    path = study / "evaluation" / panel / f"{train_seed}-{condition}" / "complete.json"
    receipt = read(path)
    episodes = receipt["episodes"]
    panel_seed, count = PANELS[panel]
    assert not receipt["updates"] and not receipt["preview"] and receipt["panel"] == panel
    assert receipt["decision_discount"] == .975 and len(episodes) == count and receipt["train_reward"] == CONDITIONS[condition]
    assert [row["planner_seed"] for row in episodes] == list(range(panel_seed, panel_seed + count))
    assert receipt["checkpoint_sha256"] == sha(checked_run(study, train_seed, condition) / "final.pt")
    np.testing.assert_array_equal([row["cube_offset_xy_m"] for row in episodes], panel_offsets(panel))
    reversals = sum(row["large_reversal_decisions"] for row in episodes)
    denominator = sum(row["fully_precontact_decisions"] for row in episodes)
    return dict(receipt=str(path), holds=receipt["hold_successes"], layouts=count,
        qualifying_unsupported_layouts=sum(row["qualifying_unsupported_decisions"] > 0 for row in episodes),
        hold_reward_positive_decisions=sum(row["hold_reward_decisions"] for row in episodes),
        median_minimum_grasp_distance_mm=float(np.median([row["min_grasp_distance_mm"] for row in episodes])),
        reversal_decisions=reversals, fully_precontact_decisions=denominator,
        reversals_per_100_precontact_decisions=100 * reversals / denominator if denominator else None,
        hold_layout_indices=[row["episode"] for row in episodes if row["hold"]],
        critic_means_across_layouts={key: float(np.mean([row["critic"][key] for row in episodes]))
                                    for key in episodes[0]["critic"]})


def maximum_paired_reset_difference(stock_directory, challenger_directory, layouts):
    largest = 0.
    for index in range(1, layouts + 1):
        states = []
        for directory in (stock_directory, challenger_directory):
            with (directory / f"layout-{index:02d}/scoring.jsonl").open() as stream:
                reset = json.loads(stream.readline())
            states.append(np.asarray(reset["joint_pos"] + reset["cube_pos_m"] + reset["cube_pos_in_hand_m"]))
        largest = max(largest, float(abs(states[0] - states[1]).max()))
    assert largest < 1e-6
    return largest


def final_zero_credit_returns(evaluation):
    base = Path(evaluation["receipt"]).parent
    receipt = read(Path(evaluation["receipt"]))
    verified, returns = [], []
    for episode in receipt["episodes"]:
        if episode["longest_unsupported_hold_ticks"] > 2:
            continue
        folder = base / f"layout-{episode['episode']:02d}"
        states = trace_rows(folder / "scoring.jsonl")
        start, final = (states[0], states[-1])
        cube_displacement = np.linalg.norm(np.subtract(final["cube_pos_m"], start["cube_pos_m"]))
        end_distance = np.linalg.norm(np.subtract(final["cube_pos_in_hand_m"], [0., 0., .103]))
        start_distance = np.linalg.norm(np.subtract(start["cube_pos_in_hand_m"], [0., 0., .103]))
        phi_end = 3 * (1 - np.clip((end_distance + cube_displacement) / .45, 0, 1))
        phi_start = 3 * (1 - np.clip(start_distance / .45, 0, 1))
        with np.load(folder / "decision-trace.npz") as data:
            rewards = data["rewards"]
            returned = np.dot(rewards, .975 ** np.arange(len(rewards)))
        terminal = .975 ** len(rewards) * phi_end
        np.testing.assert_allclose(returned + phi_start, terminal, atol=1e-7)
        verified.append(float(terminal))
        returns.append(float(returned))
    return dict(verified_zero_credit_layouts=len(verified),
                observed_discounted_terminal_contribution_range=[min(verified), max(verified)] if verified else None,
                observed_discounted_return_range=[min(returns), max(returns)] if returns else None)


def report(study, panel):
    seal(study)
    findings = {}
    for seed in SEEDS if panel == "final" else SEEDS[:1]:
        trials = {}
        protocols = []
        for condition in CONDITIONS:
            run = checked_run(study, seed, condition)
            trials[condition] = dict(checkpoint=str(run / "final.pt"), replay=coverage(run),
                                    evaluation=evaluation_summary(study, panel, seed, condition))
            if condition == "decision-pickup":
                trials[condition]["reward_discovery"] = reward_discovery(run)
                if panel == "final":
                    trials[condition]["evaluation"]["zero_early_credit_returns"] = final_zero_credit_returns(
                        trials[condition]["evaluation"])
            protocol = read(run / "protocol.json")
            train = [row["cube_offset_xy_m"] for row in trace_rows(run / "episodes.jsonl") if row["split"] == "train"]
            protocols.append((protocol["initial_weight_sha256"], protocol["eval_cube_offsets_xy_m"], train))
        assert protocols[0] == protocols[1] and len(protocols[0][2]) == 80
        stock, challenger = (trials[condition]["evaluation"] for condition in CONDITIONS)
        base_rate, new_rate = (row["reversals_per_100_precontact_decisions"] for row in (stock, challenger))
        reduction = 1 - new_rate / base_rate if base_rate and new_rate is not None else None
        paired_reset_difference = maximum_paired_reset_difference(
            Path(stock["receipt"]).parent, Path(challenger["receipt"]).parent, stock["layouts"])
        findings[str(seed)] = dict(conditions=trials, matching_initial_weight_sha256=protocols[0][0],
            matching_80_training_offsets=True, matching_periodic_and_frozen_evaluation_offsets=True,
            max_paired_frozen_reset_position_difference_rad_or_m=paired_reset_difference,
            hold_difference=challenger["holds"] - stock["holds"], reversal_rate_relative_reduction=reduction)
        if panel == "final":
            findings[str(seed)].update(hold_target_met=challenger["holds"] >= 20,
                stutter_target_met=reduction is not None and reduction >= .8)
    details = dict(predeclared_challenger="decision-pickup", training_conditions=CONDITIONS,
        qualification_camera="front_oblique", panel=panel, results=findings,
        calibration_units="Each critic is evaluated against its own training reward units. Errors across conditions have different scales.")
    if panel == "final":
        timings = {f"{seed}-{condition}": read(study / "training" / f"{seed}-{condition}" / "completed.json")["elapsed_seconds"]
                   for seed in SEEDS for condition in CONDITIONS if (seed, condition) != (1723, "stock")}
        details.update(hold_target_met_all_seeds=all(row["hold_target_met"] for row in findings.values()),
                       stutter_target_met_all_seeds=all(row["stutter_target_met"] for row in findings.values()),
                       new_training_run_elapsed_seconds=timings, new_training_total_process_seconds=sum(timings.values()))
    write_json(study / f"{panel}-report.json", details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("seal")
    trainer = actions.add_parser("train")
    trainer.add_argument("--seed", choices=SEEDS, type=int, required=True)
    trainer.add_argument("--condition", choices=CONDITIONS, required=True)
    reporter = actions.add_parser("report")
    reporter.add_argument("--panel", choices=PANELS, required=True)
    args = parser.parse_args()
    study = args.study.resolve()
    if args.action == "seal":
        seal(study)
    elif args.action == "train":
        train(study, args.seed, args.condition)
    elif args.action == "report":
        report(study, args.panel)


if __name__ == "__main__":
    main()
