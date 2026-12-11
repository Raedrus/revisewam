"""Tests over the immutable receipts and the complete executed cohort."""
import numpy as np

from training.fixture_seat_evaluation.terminal import SeatGeometry, score_terminal
from training.rack_skills import finger_gap_m, tip_pose

from .common import OUT, protected_snapshot, read, verify, verify_branch, verify_decisions, verify_start
from .diagnose_archived import SEEDS, verify_archives
from .protocol import design, disjoint, verify_precommit


def test_archived_reproduction():
    data = read(OUT / "diagnosis/archived_bc.json")
    assert data["passed"]
    assert data["seals"] == verify_archives()
    for fixture, counts in (("B", [6, 7, 9]), ("C", [0, 0, 0])):
        rows = data["fixtures"][fixture]["summary"]["forecast"]["original"]
        assert [rows[str(s)]["weighted"]["seats"] for s in SEEDS] == counts


def test_cohort():
    manifest = verify_precommit()
    assert manifest == read(OUT / "manifest.json")
    assert manifest["scenes"] == design()["scenes"]
    assert len(manifest["scenes"]) == 32 and manifest["count"] == 96
    assert sum(j["side"] == "left" for j in manifest["scenes"]) == 8
    assert all(j["side"] != "left" or (j["stop_gap_mm"] is None and j["pickup_condition"] == "free")
               for j in manifest["scenes"])
    assert len(disjoint(manifest)) == len(read(OUT / "precommit.json")["historical_identities"])


def test_branch_lineage():
    manifest = verify_precommit()
    decision_hash, _ = verify_decisions(manifest)
    for job in manifest["scenes"]:
        ident = job["scene_id"]
        verify_start(ident)
        for cmd, tid in job["branches"].items():
            verify_branch(ident, tid, int(cmd), decision_hash)
    assert len(list((OUT / "audit/attempts").iterdir())) == 96
    assert (OUT / "decisions-issued.json").stat().st_mtime_ns <= (OUT / "decisions.json").stat().st_mtime_ns
    assert (OUT / "decisions.json").stat().st_mtime_ns <= (OUT / "decisions.sha256.json").stat().st_mtime_ns


def test_all_terminal_verdicts():
    from .scene_runner import seat_from_b_bounds

    manifest = verify_precommit()
    scored = 0
    for job in manifest["scenes"]:
        geometry = read(OUT / "audit/capture-geometry" / f"{job['scene_id']}.json")
        seat = seat_from_b_bounds(geometry["usd_prim_bounds"])
        assert abs(seat.floor_z_m - .009) <= 1e-5
        np.testing.assert_allclose(np.subtract(seat.upper_xy_m, seat.lower_xy_m), (.094, .028), atol=2e-5, rtol=0)
        for tid in job["branches"].values():
            audit = OUT / "audit/trials" / tid
            gt, info = (read(audit / f) for f in ("ground-truth.json", "outcomes.json"))
            actual = SeatGeometry(**gt["seat_geometry"])
            readback = seat_from_b_bounds(gt["usd_prim_bounds"])
            assert actual == SeatGeometry(readback.floor_z_m, list(readback.lower_xy_m), list(readback.upper_xy_m))
            np.testing.assert_allclose(actual.lower_xy_m, seat.lower_xy_m, atol=1e-7, rtol=0)
            np.testing.assert_allclose(actual.upper_xy_m, seat.upper_xy_m, atol=1e-7, rtol=0)
            assert gt["terminal_tick"] - info["withdrawn_tick"] == info["settle_ticks"] == 45
            assert info["max_start_joint_delta"] == 0.
            q = np.asarray(gt["terminal_joints"], dtype=np.float32)
            expected = score_terminal(gt["verdict"]["root_link_state_w"], actual,
                                      tip_z_m=float(tip_pose(q)[0][2]), finger_gap_m=finger_gap_m(q))
            assert expected == gt["verdict"]
            scored += 1
    assert scored == 96


def test_archives_unchanged():
    precommit = read(OUT / "precommit.json")
    key = "outputs/fixture-b-zeroshot-v1/protected-before.json"
    verify(OUT, {"protected-before.json": precommit["sources"][key]})
    before = read(OUT / "protected-before.json")
    after = protected_snapshot()
    assert before.keys() == after.keys()
    assert [path for path in before if before[path] != after[path]] == []
