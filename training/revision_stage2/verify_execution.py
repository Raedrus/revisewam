"""Read-only verification of newly executed Fixture B development branches.

The runner records the reset mismatch, not a second independent q0 trace.
Check its exact-zero report, the copied start arrays and every saved FK tip.
A missed grasp, failed carry, or unavailable diagnostic remains in the row.
"""
from pathlib import Path
import json
import math

import numpy as np

from training.fixture_b_zeroshot.common import GOAL, START_FILES, digest, receipt_files, verify
from training.fixture_b_zeroshot.diagnose_archived import COMMANDS
from training.fixture_b_zeroshot.scene_runner import seat_from_b_bounds
from training.fixture_seat_evaluation.terminal import score_terminal
from training.rack_skills import finger_gap_m, tip_pose


_PRIMS = tuple("/World/Fixture/" + name for name in (
    "Seat", "EndStopFar", "EndStopNear", "GuideFarL", "GuideNearL", "GuideFarR", "GuideNearR",
))


def _unique(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return values


def _read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _hashes(root, path, required):
    entries = _read(path)
    _check(set(entries) == set(required), f"Unexpected receipt membership in {path}")
    verify(root, entries)


def _population(out, manifest):
    jobs = manifest["scenes"]
    _check(jobs and manifest.get("split") == "development" and manifest["fixture"] == "B"
           and tuple(manifest["commands"]) == COMMANDS,
           "Expected a nonempty Fixture B development command bank")
    scenes, trials = set(), set()
    for job in jobs:
        scene = job["scene_id"]
        _check(scene not in scenes and job["side"] in GOAL
               and list(job["carry_goal_pose"]) == GOAL[job["side"]]
               and job["lip"] in ("near", "far")
               and tuple(sorted(job["order"])) == COMMANDS
               and set(job["branches"]) == set(map(str, COMMANDS)),
               f"Invalid scene, goal or commands for {scene}")
        scenes.add(scene)
        for tid in job["branches"].values():
            _check(tid not in trials, f"Duplicate trial {tid}")
            trials.add(tid)
    _check(manifest["count"] == len(trials) and not scenes & trials, "Branch count or ID collision")
    for folder, expected in (("starts", scenes), ("audit/attempts", trials),
                             ("trials", trials), ("audit/trials", trials), ("scoring", trials),
                             ("audit/capture-geometry", {f"{s}.json" for s in scenes})):
        _check({p.name for p in (out / folder).iterdir()} == expected, f"Wrong population in {folder}")
    return scenes


def _seat(entry, goal):
    bounds = entry["usd_prim_bounds"]
    # seat_from_b_bounds unpacks dict.values() positionally. JSON may be sorted.
    _check(set(bounds) == set(_PRIMS) and all(np.shape(v) == (2, 3) for v in bounds.values()),
           "Invalid Fixture B USD prim membership or dimensions")
    seat = seat_from_b_bounds({key: bounds[key] for key in _PRIMS})
    center = np.mean((seat.lower_xy_m, seat.upper_xy_m), axis=0)
    _check(np.allclose(center, goal[:2], rtol=0, atol=1e-5) and entry["seat_geometry"] == {
        "floor_z_m": seat.floor_z_m, "lower_xy_m": list(seat.lower_xy_m),
        "upper_xy_m": list(seat.upper_xy_m),
    }, "USD seat geometry or goal mismatch")
    return seat


def _encoders(folder, start=None):
    shapes = {"q_start": (9,), "tip_start": (3,)}
    if start is not None:
        shapes.update(q_lift=(9,), tip_lift=(3,), q_arrival_hist=(4, 9), tip_arrival=(3,))
    with np.load(folder / "encoders.npz", allow_pickle=False) as data:
        _check(sorted(data.files) == sorted(shapes), f"Wrong encoder fields in {folder}")
        arrays = {k: data[k] for k in shapes}
    for k, value in arrays.items():
        _check(value.shape == shapes[k] and value.dtype == np.float32 and np.isfinite(value).all(),
               f"Invalid {k} in {folder}")
        if start is not None and k in start:
            _check(np.array_equal(value, start[k]), f"Start encoder mismatch in {folder}")
    for phase in (("start", "lift", "arrival") if start is not None else ("start",)):
        q = arrays["q_arrival_hist"][-1] if phase == "arrival" else arrays[f"q_{phase}"]
        _check(np.array_equal(arrays[f"tip_{phase}"], tip_pose(q)[0].astype(np.float32)),
               f"Misaligned {phase} tip in {folder}")
    return arrays


def _branch(out, job, cmd, decision_hash, sealed_ns, start, capture):
    scene, tid = job["scene_id"], job["branches"][str(cmd)]
    path = out / "audit/attempts" / tid / "receipt.json"
    receipt = _read(path)
    _check((receipt["scene_id"], receipt["trial_id"], receipt["command_mm"],
            receipt["decision_seal_sha256"]) == (scene, tid, cmd, decision_hash),
           f"Receipt identity mismatch for {tid}")
    _check(type(receipt["started_ns"]) is int
           and sealed_ns <= receipt["started_ns"] <= path.stat().st_mtime_ns,
           f"Decision seal chronology mismatch for {tid}")
    _check(set(receipt["files_sha256"]) == set(receipt_files(tid)), f"Wrong branch files for {tid}")
    verify(out, receipt["files_sha256"])
    trial = out / "trials" / tid
    record = _read(trial / "record.json")
    _check(record == dict(trial_id=tid, scene_group=scene, grasp_offset_mm=cmd,
                          carry_goal_pose=job["carry_goal_pose"]), f"Trial record mismatch for {tid}")
    _encoders(trial, start)
    audit = out / "audit/trials" / tid
    outcome = _read(audit / "outcomes.json")
    gt = _read(audit / "ground-truth.json")
    _check(outcome["trial_id"] == tid and gt["decision_seal_sha256"] == decision_hash
           and type(outcome["max_start_joint_delta"]) in (int, float)
           and outcome["max_start_joint_delta"] == 0, f"Invalid start or lineage for {tid}")
    lifted, arrived = outcome["lifted"], outcome["arrived"]
    _check(type(lifted) is bool and type(arrived) is bool and (not arrived or lifted),
           f"Inconsistent transport flags for {tid}")
    for field in ("start_tab_rgb_delta_mm", "held_offset", "depth_mm", "top_y"):
        value = outcome[field]
        _check(value is None or (type(value) in (int, float) and math.isfinite(value)),
               f"Invalid {field} for {tid}")
    delta = outcome["start_tab_rgb_delta_mm"]
    _check(delta is None or delta >= 0, f"Invalid start RGB distance for {tid}")
    ticks = gt["terminal_tick"], outcome["withdrawn_tick"], outcome["settle_ticks"]
    _check(all(type(t) is int and t >= 0 for t in ticks) and ticks[0] - ticks[1] == ticks[2] == 45,
           f"Invalid settlement for {tid}")
    seat = _seat(gt, job["carry_goal_pose"])
    _check(gt["usd_prim_bounds"] == capture["usd_prim_bounds"], f"Fixture changed for {tid}")
    joints = np.asarray(gt["terminal_joints"], dtype=np.float32)
    _check(joints.shape == (9,) and np.isfinite(joints).all(), f"Invalid terminal joints for {tid}")
    verdict = score_terminal(gt["verdict"]["root_link_state_w"], seat,
                             tip_z_m=float(tip_pose(joints)[0][2]), finger_gap_m=finger_gap_m(joints))
    _check(verdict == gt["verdict"], f"PhysX verdict mismatch for {tid}")
    return verdict["status"], outcome


def verify_execution(out: Path, manifest: dict, decision_hash: str) -> list[dict]:
    """Verify the complete population and return statuses and raw events in command order."""
    scenes = _population(out, manifest)
    seal = out / "decisions.sha256.json"
    _check(digest(seal) == decision_hash, "Wrong decision seal digest")
    _hashes(out, seal, {"decisions.json", "decisions-issued.json", "precommit.sha256.json", "lock.json",
                        *(f"starts/{s}/receipt.json" for s in scenes),
                        *(f"audit/capture-geometry/{s}.json" for s in scenes)})
    _hashes(out, out / "precommit.sha256.json", {"manifest.json", "precommit.json"})
    decisions = _read(out / "decisions.json")
    _check(_read(out / "manifest.json") == manifest and set(decisions["scenes"]) == scenes
           and tuple(decisions["commands_mm"]) == COMMANDS, "Manifest or decision membership mismatch")
    sealed_ns = seal.stat().st_mtime_ns
    rows = []
    for job in manifest["scenes"]:
        scene = job["scene_id"]
        folder = out / "starts" / scene
        _hashes(folder, folder / "receipt.json", START_FILES)
        start = _encoders(folder)
        capture = _read(out / f"audit/capture-geometry/{scene}.json")
        _seat(capture, job["carry_goal_pose"])
        branches = [_branch(out, job, cmd, decision_hash, sealed_ns, start, capture) for cmd in COMMANDS]
        rows.append(job | dict(status=[s for s, _ in branches], outcomes=[o for _, o in branches]))
    return rows
