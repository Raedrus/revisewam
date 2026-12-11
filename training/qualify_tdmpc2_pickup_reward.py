"""Verify decision-scale pickup shaping on original motor and scoring logs."""

import argparse
import json
from pathlib import Path

import numpy as np

from .qualify_tdmpc2_pickup_planner import ARCHIVE, BASELINE
from .tdmpc2_panda_online import write_json
from .tdmpc2_pickup_reward import DecisionPickupReward, PICKUP_REWARD_SPEC
from .tdmpc2_rgb import camera_pixels
from .tdmpc2_train import ROOT


GAMMA = .975


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def label_episode(rows):
    cube = np.array([row["cube_pos_m"] for row in rows])
    masks = np.array([row["contact_substeps"] for row in rows])
    hand = np.array([row["cube_pos_in_hand_m"] for row in rows])
    distance = np.linalg.norm(hand - [0, 0, .103], axis=1)
    grip = np.all((masks & 4) != 0, axis=1)
    supported = np.any((masks & (1 | 8 | 16)) != 0, axis=1)
    valid = grip & ~supported & (cube[:, 2] > cube[0, 2] + .005) & (distance <= .045)
    # Vector reconstruction independent of the adapter and its state variable.
    t = np.arange(len(rows))
    streak = t - np.maximum.accumulate(np.where(valid, 0, t))
    high_water = np.maximum.accumulate(streak)
    success = streak >= 90
    archived = [row.get("hold_reward") for row in rows[1:]]
    if archived[0] is not None:
        np.testing.assert_array_equal(success[1:], archived)
    return cube, distance, streak, high_water, success


def audit_trace(rows):
    cube, distance, streak, high_water, success = label_episode(rows)
    trace = DecisionPickupReward(cube[0], distance[0], GAMMA)
    terminal = np.arange(0, len(rows), 3)
    approach_check = 3 * (1 - np.clip((distance + np.linalg.norm(cube - cube[0], axis=1)) / .45, 0, 1))
    approach_check = approach_check[terminal]
    approach_check = GAMMA * approach_check[1:] - approach_check[:-1]
    ticks = high_water[terminal]
    early_check = np.diff(np.interp(ticks, [0, 2, 12, 90], [0, 0, 1, 3]))
    approach, early = np.array([trace.transition(cube[t], distance[t], high_water[t]) for t in terminal[1:]]).T
    np.testing.assert_allclose(approach, approach_check, atol=1e-12)
    np.testing.assert_allclose(early, early_check, atol=1e-12)
    assert min(early) >= 0 and sum(early) <= 3 + 1e-12
    first_credit = np.flatnonzero(early > 0)
    first_stock = np.flatnonzero(success)
    return dict(motor_ticks=len(rows) - 1, decisions=len(terminal) - 1,
                trailing_motor_ticks_outside_full_decisions=(len(rows) - 1) % 3,
                maximum_true_unsupported_streak=int(streak.max()), sustained_hold=bool(success.any()),
                sustained_scoring_ticks=int(success[1:].sum()),
                first_sustained_scoring_tick=int(first_stock[0]) if len(first_stock) else None,
                first_early_credit_decision=int(first_credit[0] + 1) if len(first_credit) else None,
                approach_reward_sum=float(approach.sum()), approach_reward_max=float(approach.max()),
                approach_reward_min=float(approach.min()), early_credit_sum=float(early.sum()),
                early_credit_decisions=int((early > 0).sum()),
                supported_slide_max_mm=float(1e3 * np.linalg.norm((cube - cube[0])[:, :2], axis=1)[
                    np.any((np.array([row["contact_substeps"] for row in rows]) & 8) != 0, axis=1)].max(initial=0)),
                previous_shaping_sum=float(sum(row.get("shaping_reward") or 0 for row in rows[1:])))


def reward_edge_cases():
    cube = np.array([0., 0., .025])
    hold = cube + [0., 0., .020]
    hover = DecisionPickupReward(cube, .06, GAMMA)
    static = [hover.transition(cube, .06, 0) for _ in range(100)]
    assert all(progress < 0 and credit == 0 for progress, credit in static)

    slide = DecisionPickupReward(cube, .150, GAMMA)
    slide_results = []
    for shift in (.01, .03, .06, .09, .125):
        # A supported cube slides directly toward a stationary gripper, so the
        # relative distance decreases by exactly the amount of the displacement.
        slide_results.append(slide.transition(cube + [shift, 0., 0.], .150 - shift, 0))
    assert all(progress <= 0 and credit == 0 for progress, credit in slide_results)

    lift = DecisionPickupReward(cube, .10, GAMMA)
    no_award = [lift.transition(hold, .01, count)[1] for count in (1, 2, 2, 2)]
    repeated = [lift.transition(hold, .01, count)[1] for count in (6, 6, 6, 6, 12, 12, 12, 89, 90, 91)]
    np.testing.assert_allclose(no_award, np.zeros(4), atol=1e-12)
    np.testing.assert_allclose(repeated, [.4, 0, 0, 0, .6, 0, 0, 77/39, 1/39, 0], atol=1e-12)

    def row(z, mask):
        return dict(cube_pos_m=[0., 0., z], contact_substeps=[mask] * 4, cube_pos_in_hand_m=[0., 0., .103])

    unsupported = row(.045, 4)
    supported = row(.025, 8)
    camera = row(.045, 5)  # divider support plus cube/gripper contact
    interrupted = ([supported] + [unsupported] * 89 + [camera] + [unsupported] * 89 +
                   [supported] + [unsupported] * 90)
    _, _, streak, high_water, success = label_episode(interrupted)
    assert streak[89] == 89 and streak[90] == 0 and streak[180] == 0
    assert list(np.flatnonzero(success)) == [270] and high_water[-1] == 90
    assert audit_trace(interrupted)["early_credit_sum"] == 3

    # Exact potential telescoping over an oscillatory approach/retreat.
    distances = [.26, .22, .25, .19, .26] * 20
    task = DecisionPickupReward(cube, distances[0], GAMMA)
    start_potential = task.potential
    returns = [task.transition(cube, d, 0)[0] for d in distances[1:]]
    np.testing.assert_allclose(np.dot(GAMMA**np.arange(len(returns)), returns),
                               GAMMA**len(returns) * task.potential - start_potential, atol=1e-12)
    return dict(static_hover_decisions=len(static), stationary_arm_slide_max_mm=125,
                first_two_unsupported_ticks_credit=0, repeated_six_tick_lift_additional_credit=0,
                early_credit_through_tick_90=float(sum(repeated)), interrupted_89_tick_streaks=2,
                success_first_tick_of_uninterrupted_run=90, telescoping_decisions=len(returns))


def old_reporting():
    root = ARCHIVE / "mppi-onset-live-1723"
    protocol = json.loads((root / "run/protocol.json").read_text())
    observed = next(line for line in (root / "run.log").read_text().splitlines() if line.startswith("Buffer capacity: "))
    actual = int(observed.removeprefix("Buffer capacity: ").replace(",", ""))
    assert actual == 16200 and protocol["max_replay_rows"] == 1600
    original_logger = read_rows(root / "run/metrics.jsonl")
    return dict(source_protocol=str(root / "run/protocol.json"), source_log=str(root / "run.log"),
        historical_reported_onset_replay_rows=protocol["max_replay_rows"], actual_onset_replay_capacity_rows=actual,
        historical_train_logged_episode_length=sorted({r["episode_length"] for r in original_logger if r["category"] == "train"}),
        historical_eval_logged_episode_length=sorted({r["episode_length"] for r in original_logger if r["category"].endswith("eval")}),
        observed_decisions_per_episode=200, rows_per_inserted_episode_including_reset=201)


def group_summary(episodes):
    return dict(episodes=len(episodes), motor_ticks=sum(x["motor_ticks"] for x in episodes),
        full_decisions_audited=sum(x["decisions"] for x in episodes), sustained_hold_episodes=sum(x["sustained_hold"] for x in episodes),
        sustained_scoring_ticks=sum(x["sustained_scoring_ticks"] for x in episodes),
        early_credit_episodes=sum(x["early_credit_sum"] > 0 for x in episodes),
        early_credit_decisions=sum(x["early_credit_decisions"] for x in episodes),
        early_credit_before_first_sustained_score_everywhere=all(
            x["first_early_credit_decision"] * 3 < x["first_sustained_scoring_tick"] for x in episodes if x["sustained_hold"]))


def audit_native_smoke(root):
    protocol = json.loads((root / "protocol.json").read_text())
    complete = json.loads((root / "complete.json").read_text())
    assert protocol["reward_mode"] == "decision-pickup" and complete["training_steps"] == 1200
    assert complete["updates"] == 1199 and protocol["max_replay_rows"] == 1400
    results = []
    for folder in sorted((root / "recordings").iterdir()):
        rows = read_rows(folder / "scoring.jsonl")
        decisions = read_rows(folder / "decisions.jsonl")
        motor = read_rows(folder / "motor.jsonl")
        cube, distance, _, high_water, success = label_episode(rows)
        potential = 3 * (1 - np.clip((distance + np.linalg.norm(cube - cube[0], axis=1)) / .45, 0, 1))
        potential = potential[::3]
        newly_earned_credit = np.diff(np.interp(high_water[::3], [0, 2, 12, 90], [0, 0, 1, 3]))
        expected_shaping = GAMMA * potential[1:] - potential[:-1] + newly_earned_credit
        total = expected_shaping + success[1:].reshape(-1, 3).sum(1)
        logged_motor_shaping = np.array([row["shaping_reward"] for row in rows[1:]]).reshape(-1, 3)
        np.testing.assert_allclose(logged_motor_shaping[:, :2], 0, atol=1e-12)
        np.testing.assert_allclose(logged_motor_shaping[:, 2], expected_shaping, atol=1e-12)
        actual = np.array([row["reward"] for row in decisions])
        np.testing.assert_allclose(actual, total, atol=1e-7)
        assert len(decisions) == 200 and len(motor) == 601 and decisions[-1]["done"]
        motor_actions = np.array([row["action"] for row in motor[1:]])
        np.testing.assert_array_equal(motor_actions, np.repeat([row["action"] for row in decisions], 3, axis=0))
        receipt = json.loads((folder / "receipt.json").read_text())
        rgb_shape, raw_shape = receipt["model_rgb_shape"], receipt["workspace_rgb_shape"]
        assert rgb_shape == [201, 9, 64, 64] and raw_shape == [480, 640, 3]
        model = np.load(folder / "model-rgb.npy")
        history = np.maximum(0, np.arange(len(model))[:, None] + [-2, -1, 0])
        np.testing.assert_array_equal(model, model[:, -3:][history].reshape(model.shape))
        rgb_checks = 0
        if folder.name in ("train-0006", "eval-02-step-0001200-layout-01"):
            raw = np.memmap(folder / "workspace.rgb", dtype=np.uint8, mode="r", shape=(201, *raw_shape))
            for image, actual_input in zip(raw, model):
                np.testing.assert_array_equal(camera_pixels(image), actual_input[-3:])
                rgb_checks += 1
        results.append(dict(episode=folder.name, decisions=len(decisions), max_float32_reward_error=float(abs(total-actual).max()),
            hold_ticks=int(success.sum()), learned_decisions=sum(row["source"] == "train_mppi" for row in decisions),
            raw_to_production_rgb_frames_verified=rgb_checks))
    assert any(row["learned_decisions"] == 199 for row in results)
    assert sum(row["raw_to_production_rgb_frames_verified"] for row in results) == 402
    return dict(run=str(root.resolve()), complete=complete, replay_capacity_rows=protocol["max_replay_rows"],
                episodes=results, decisions_verified=sum(x["decisions"] for x in results))


def zero_credit_returns(smoke):
    sources = {
        "original_stock_training_rescored_with_revised_reward": sorted((BASELINE / "recordings").glob("train-*/scoring.jsonl")),
        "revised_short_scratch_smoke": sorted((smoke / "recordings").glob("train-*/scoring.jsonl")),
    }
    groups = {}
    for source, paths in sources.items():
        matches = []
        for path in paths:
            cube, distance, _, high_water, success = label_episode(read_rows(path))
            if high_water[-1] > 2:
                continue
            assert not success.any()
            potential = 3. * (1 - np.clip((distance + np.linalg.norm(cube - cube[0], axis=1)) / .45, 0, 1))[::3]
            transition = GAMMA * potential[1:] - potential[:-1]
            restored = np.dot(GAMMA**np.arange(len(transition)), transition)
            end = GAMMA**len(transition) * potential[-1]
            np.testing.assert_allclose(restored + potential[0], end, atol=1e-12)
            if source == "revised_short_scratch_smoke":
                observed = [row["reward"] for row in read_rows(path.parent / "decisions.jsonl")]
                np.testing.assert_allclose(transition, observed, atol=1e-7)
            matches.append(dict(episode=path.parent.name, undiscounted=float(transition.sum()), discounted=float(restored),
                                reset_potential=float(potential[0]), discounted_terminal_contribution=float(end)))
        values = ("undiscounted", "discounted", "reset_potential", "discounted_terminal_contribution")
        groups[source] = dict(complete_episodes=len(paths), zero_early_credit_episodes=len(matches),
            ranges={key: [min(row[key] for row in matches), max(row[key] for row in matches)] for key in values},
            measurements=matches)
    return dict(gamma=GAMMA, decisions=200, terminal_contribution_cap=3 * GAMMA ** 200, groups=groups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke-run", type=Path)
    parser.add_argument("--zero-credit-return-smoke", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.smoke_run:
        write_json(args.output / "summary.json", audit_native_smoke(args.smoke_run))
        return
    if args.zero_credit_return_smoke:
        write_json(args.output / "summary.json", zero_credit_returns(args.zero_credit_return_smoke))
        return
    edge_cases = reward_edge_cases()
    online, legacy = [], []
    for path in sorted((BASELINE / "recordings").glob("*/scoring.jsonl")):
        split = "train" if path.parent.name.startswith("train-") else "dev"
        online.append(dict(source=path.parent.name, split=split, **audit_trace(read_rows(path))))
    root = ROOT / "outputs/task1_rig2"
    for entry in json.loads((root / "index.json").read_text()):
        legacy.append(dict(source=entry["episode_id"], split=entry["split"],
                           **audit_trace(read_rows(root / entry["path"] / "trajectory.jsonl"))))
    archive_episode_67 = next(row for row in online if row["source"] == "train-0067")
    assert archive_episode_67["supported_slide_max_mm"] > 100
    write_json(args.output / "summary.json", dict(reward_spec=PICKUP_REWARD_SPEC, gamma=GAMMA,
        history_corrections=old_reporting(), edge_cases=edge_cases,
        groups={"online_train": group_summary([x for x in online if x["split"] == "train"]),
                "online_dev": group_summary([x for x in online if x["split"] == "dev"]),
                "historical_expert": group_summary(legacy)},
        archival_supported_slide=archive_episode_67, online_episodes=online, expert_episodes=legacy))


if __name__ == "__main__":
    main()
