"""Verify the matched TD-MPC2 experiment and summarize paired physical rollouts."""
from collections import Counter
import json
from math import comb

import numpy as np

from .tdmpc2_matched_replay import BRANCHES, OUT, digest, protocol, read, write


def load_trace(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit_pair(a, b):
    trace0, trace1 = (load_trace(p / "trace.jsonl") for p in (a, b))
    rgb0, rgb1 = (np.load(p / "rgb.npy", mmap_mode="r") for p in (a, b))
    return {
        "reset_joints_max_abs": float(np.max(np.abs(np.subtract(trace0[0]["joint_pos"], trace1[0]["joint_pos"])))),
        "reset_cube_max_abs_m": float(np.max(np.abs(np.subtract(trace0[0]["cube_pos_m"], trace1[0]["cube_pos_m"])))),
        "reset_rgb_mae": float(np.abs(rgb0[0].astype(np.float32) - rgb1[0]).mean()),
    }


def collect_report(spec):
    totals = {b: Counter() for b in BRANCHES}
    reset_checks = []
    for layout in spec["collect"]:
        group = OUT / "collect" / layout["layout_id"]
        for branch in BRANCHES:
            score = read(group / branch / "score.json")
            totals[branch].update(
                episodes=1, holds=int(score["verified_hold"]), successes_with_empty_close=int(
                    score["verified_hold"] and score["empty_close_ticks"] > 0),
                empty_close_episodes=int(score["empty_close_ticks"] > 0),
                divider_contact_episodes=int(score["gripper_wall_ticks"] > 0),
                positive_ticks=score["positive_ticks"],
            )
            reset_checks.append(audit_pair(group / "nominal", group / branch))
    return totals, reset_checks


def verification():
    from .tdmpc2_train import hold_reward

    spec = protocol()
    arms = ("archive", "matched")
    checkpoints = {arm: digest(OUT / arm / "final.pt") for arm in arms}
    controls = read(OUT / "archive/protocol.json")
    matched = read(OUT / "matched/complete.json")
    assert controls["seed"] == spec["seed"]
    assert controls["updates"] == matched["updates"] == spec["updates"]
    assert controls["batch"] == spec["batch"]
    assert set(controls["observation"]) == {"two-camera RGB", "measured joints"}
    assert matched["matched_updates"] + matched["archive_updates"] == spec["updates"]
    totals, collect_resets = collect_report(spec)
    pairs = []
    eval_resets = []
    for layout in spec["eval"]:
        root = OUT / "eval" / layout["layout_id"]
        result = {"layout": layout["layout_id"]}
        for arm in arms:
            folder = root / arm
            score = read(folder / "score.json")
            assert score["checkpoint_sha256"] == checkpoints[arm], arm
            assert len(score["first_three_predicted_immediate_rewards"]) == 3
            rows = load_trace(folder / "trace.jsonl")
            assert len(rows) == spec["eval_ticks"] + 1
            reward = hold_reward(rows)
            assert reward[:4].sum() == 0 and score["verified_hold"] == bool(reward.any())
            assert int(reward.sum()) == score["positive_ticks"]
            result[arm] = score
        eval_resets.append(audit_pair(root / "archive", root / "matched"))
        pairs.append(result)
    for group in collect_resets, eval_resets:
        assert max(r["reset_joints_max_abs"] for r in group) < .001
        assert max(r["reset_cube_max_abs_m"] for r in group) < .0001
    b = sum(row["matched"]["verified_hold"] and not row["archive"]["verified_hold"] for row in pairs)
    c = sum(row["archive"]["verified_hold"] and not row["matched"]["verified_hold"] for row in pairs)
    n = b + c
    metrics = {}
    for arm in arms:
        scores = [row[arm] for row in pairs]
        pred = np.array([s["first_three_predicted_immediate_rewards"] for s in scores])
        metrics[arm] = dict(holds=sum(s["verified_hold"] for s in scores),
                            divider_contact=sum(s["gripper_wall_ticks"] > 0 for s in scores),
                            cube_contact=sum(s["cube_contact_ticks"] > 0 for s in scores),
                            empty_close=sum(s["empty_close_ticks"] > 0 for s in scores),
                            first_action_both_fingers_below_10mm=sum(max(s["first_target_fingers_mm"]) < 10 for s in scores),
                            fresh_steps_predicted_reward_above_half=int((pred > .5).sum()),
                            median_predicted_reward_by_step=np.median(pred, axis=0).tolist(),
                            median_cube_rise_mm=float(np.median([s["max_cube_rise_mm"] for s in scores])))
    summary = dict(collection=totals, evaluation=metrics, paired=dict(
        matched_only=b, archive_only=c, exact_mcnemar_p=min(1., 2*sum(comb(n, i) for i in range(min(b,c)+1))/2**n)),
        max_reset_errors=[{k: max(row[k] for row in group) for k in group[0]} for group in (collect_resets, eval_resets)],
        layouts=pairs, checkpoints=checkpoints)
    write(OUT / "results.json", summary)
    summary.pop("layouts")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    verification()
