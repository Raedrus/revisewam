"""Synthetic receipts only. No simulator, archived trials or decisions."""
from dataclasses import asdict
import json

import numpy as np
import pytest

from training.fixture_b_zeroshot.common import START_FILES, digest, receipt_files, seal
from training.fixture_b_zeroshot.scene_runner import seat_from_b_bounds
from training.fixture_seat_evaluation.terminal import score_terminal
from training.rack_skills import finger_gap_m, tip_pose
from training.revision_stage2.verify_execution import verify_execution


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, sort_keys=True))


def geometry():
    boxes = {
        "Seat": (.340, .115, .096, .029, .009),
        "EndStopFar": (.291, .115, .004, .030, .015),
        "EndStopNear": (.389, .115, .004, .030, .015),
        "GuideFarL": (.302, .0985, .015, .005, .018),
        "GuideNearL": (.378, .0985, .015, .005, .018),
        "GuideFarR": (.302, .1315, .015, .005, .018),
        "GuideNearR": (.378, .1315, .015, .005, .018),
    }
    bounds = {f"/World/Fixture/{name}": [[x-w/2, y-h/2, .007], [x+w/2, y+h/2, z]]
              for name, (x, y, w, h, z) in boxes.items()}
    seat = seat_from_b_bounds(bounds)
    return seat, dict(usd_prim_bounds=bounds, seat_geometry=asdict(seat))


@pytest.fixture
def panel(tmp_path):
    commands = [-12, 12, 32]
    job = dict(scene_id="s", group="s", side="right", lip="near", carry_goal_pose=[.34, .115, 0.],
               order=[32, -12, 12], branches={"-12": "a", "12": "b", "32": "c"})
    manifest = dict(split="development", fixture="B", scenes=[job], count=3, commands=commands)
    out = tmp_path
    write(out / "manifest.json", manifest)
    write(out / "precommit.json", {})
    write(out / "precommit.sha256.json", seal(out, ["manifest.json", "precommit.json"]))
    write(out / "lock.json", {})
    write(out / "decisions-issued.json", {"issued": True, "scene_count": 1})
    write(out / "decisions.json", {"commands_mm": commands, "scenes": {"s": {}}})
    start = out / "starts/s"
    start.mkdir(parents=True)
    for file in START_FILES:
        (start / file).write_bytes(b"synthetic")
    q = np.array([0.] * 7 + [.04, .04], dtype=np.float32)
    tip = tip_pose(q)[0].astype(np.float32)
    np.savez(start / "encoders.npz", q_start=q, tip_start=tip)
    write(start / "receipt.json", seal(start, START_FILES))
    seat, capture = geometry()
    write(out / "audit/capture-geometry/s.json", capture)
    decision = out / "decisions.sha256.json"
    write(decision, seal(out, ["decisions.json", "decisions-issued.json", "precommit.sha256.json",
                               "lock.json", "starts/s/receipt.json", "audit/capture-geometry/s.json"]))
    sha = digest(decision)
    for cmd in job["order"]:
        tid = job["branches"][str(cmd)]
        for path in receipt_files(tid):
            (out / path).parent.mkdir(parents=True, exist_ok=True)
            (out / path).write_bytes(b"synthetic")
        trial = out / "trials" / tid
        np.savez(trial / "encoders.npz", q_start=q, tip_start=tip, q_lift=q, tip_lift=tip,
                 q_arrival_hist=np.stack([q]*4), tip_arrival=tip)
        write(trial / "record.json", dict(trial_id=tid, scene_group="s", grasp_offset_mm=cmd,
                                          carry_goal_pose=job["carry_goal_pose"]))
        audit = out / "audit/trials" / tid
        state = [.468 if cmd == -12 else .34, .115, .019 if cmd == 32 else .015, 1., *([0.] * 9)]
        verdict = score_terminal(state, seat, tip_z_m=float(tip_pose(q)[0][2]), finger_gap_m=finger_gap_m(q))
        write(audit / "ground-truth.json", dict(**capture, verdict=verdict, terminal_joints=q.tolist(),
                                               terminal_tick=90, decision_seal_sha256=sha))
        event = dict(trial_id=tid, lifted=cmd != -12, arrived=cmd != -12,
                     max_start_joint_delta=0., start_tab_rgb_delta_mm=None if cmd == -12 else .2,
                     held_offset=None, top_y=None, depth_mm=None, withdrawn_tick=45, settle_ticks=45)
        if cmd == -12:
            event["pickup_error"] = "synthetic localization failure"
        write(audit / "outcomes.json", event)
        write(out / f"audit/attempts/{tid}/receipt.json", dict(
            trial_id=tid, scene_id="s", command_mm=cmd, started_ns=decision.stat().st_mtime_ns,
            decision_seal_sha256=sha, files_sha256=seal(out, receipt_files(tid))))
    return out, manifest, sha


def test_canonical_sorted_keys_and_failure_retention(panel):
    row, = verify_execution(*panel)
    assert row["status"] == ["failed", "seated", "partial_seat"]
    assert [o["trial_id"] for o in row["outcomes"]] == ["a", "b", "c"]
    assert row["outcomes"][0]["pickup_error"] == "synthetic localization failure"
    assert row["outcomes"][0]["start_tab_rgb_delta_mm"] is None


@pytest.mark.parametrize("fault", [
    "start", "branch", "missing", "extra", "duplicate", "wrong_hash", "seal", "early",
    "identity", "files", "verdict", "geometry", "ticks", "transport", "goal", "q_start",
    "tip_arrival", "joint_delta", "terminal_lineage", "duplicate_key",
])
def test_reject_faults(panel, fault):
    out, manifest, sha = panel
    receipt = out / "audit/attempts/a/receipt.json"
    entry = json.loads(receipt.read_text())
    if fault == "start":
        (out / "starts/s/start-wrist.png").write_bytes(b"x")
    elif fault == "branch":
        (out / "trials/b/arrival-wrist.png").write_bytes(b"x")
    elif fault == "missing":
        receipt.unlink()
    elif fault == "extra":
        (out / "audit/attempts/extra").mkdir()
    elif fault == "duplicate":
        manifest["scenes"][0]["branches"]["12"] = "a"
    elif fault == "wrong_hash":
        sha = "0" * 64
    elif fault == "seal":
        write(out / "lock.json", {"changed": True})
    elif fault == "early":
        write(receipt, entry | dict(started_ns=0))
    elif fault == "identity":
        write(receipt, entry | dict(command_mm=12))
    elif fault == "files":
        entry["files_sha256"].popitem()
        write(receipt, entry)
    elif fault == "duplicate_key":
        receipt.write_text('{"scene_id": "s", ' + receipt.read_text()[1:])
    else:
        # Simulate a faulty writer whose files still match its own branch seal.
        if fault in ("q_start", "tip_arrival"):
            path = out / "trials/a/encoders.npz"
            with np.load(path, allow_pickle=False) as enc:
                arrays = dict(enc)
            arrays[fault][0] += 0.01
            np.savez(path, **arrays)
        elif fault == "goal":
            path = out / "trials/a/record.json"
            write(path, json.loads(path.read_text()) | dict(carry_goal_pose=[.34, -.115, 0.]))
        elif fault in ("verdict", "geometry", "terminal_lineage"):
            path = out / "audit/trials/a/ground-truth.json"
            gt = json.loads(path.read_text())
            if fault == "verdict":
                gt["verdict"]["status"] = "seated"
            elif fault == "geometry":
                gt["usd_prim_bounds"]["/World/Fixture/Seat"][1][2] += .01
            else:
                gt["decision_seal_sha256"] = "0" * 64
            write(path, gt)
        else:
            path = out / "audit/trials/a/outcomes.json"
            change = {"ticks": dict(withdrawn_tick=46), "transport": dict(arrived=True),
                      "joint_delta": dict(max_start_joint_delta=.0001)}[fault]
            write(path, json.loads(path.read_text()) | change)
        write(receipt, entry | dict(files_sha256=seal(out, receipt_files("a"))))
    with pytest.raises((ValueError, FileNotFoundError)):
        verify_execution(out, manifest, sha)


def test_other_split_stops_before_file_access(tmp_path):
    with pytest.raises(ValueError, match="development"):
        verify_execution(tmp_path, {"scenes": [{}], "split": "confirmation"}, "")
