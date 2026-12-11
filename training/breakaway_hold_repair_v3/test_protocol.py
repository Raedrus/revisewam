"""Verify the acquisition contract and on-disk receipts reached by the run."""
from itertools import product

import pytest

from training.guide_reversal.review import completed, terminal_labels

from .common import CANDIDATE_Z_M, DEEP_HOLDS, OUT, ROOT, SETTINGS, WINNERS, read, verify, write
from .protocol import disjoint, load_stage, verify_v2
from .smoke import gate


def test_smoke_manifest():
    receipt = read(OUT / "smoke-precommit.json")
    verify(ROOT, receipt["sources"])
    verify(OUT, receipt["outputs"])
    _, manifest, sessions = load_stage("smoke")
    assert len(sessions) == 1 and manifest["count"] == 12
    jobs = sessions[0]["jobs"]
    assert {(j["setting"], j["grasp_offset_mm"], j["grasp_z_m"]) for j in jobs} == set(
        product(SETTINGS, DEEP_HOLDS, CANDIDATE_Z_M))
    assert len({tuple(j["reset_jitter"]) for j in jobs}) == 1
    disjoint({"smoke": sessions})


def test_smoke_gate_intersection():
    rows = [dict(grasp_z_m=z, setting=setting, grasp_offset_mm=hold, lifted=True, arrived=True,
                 label="seated" if hold == WINNERS[setting] else "missed",
                 depth_mm=depth, top_y=365)
            for z, depth in zip(CANDIDATE_Z_M, (-10.0, -11.5, -13.0), strict=True)
            for setting, hold in product(SETTINGS, DEEP_HOLDS)]
    assert gate(rows)["deep_z_m"] == .0175
    for row in rows:
        if row["grasp_offset_mm"] == 12:
            row["top_y"] = 354
    assert gate(rows)["deep_z_m"] is None and not gate(rows)["passed"]


def test_smoke_receipts_and_result():
    folder, _, sessions = load_stage("smoke")
    completed(folder, sessions)
    path = OUT / "results/smoke.json"
    if not path.exists():
        pytest.skip("Smoke review has not reached the gate")
    result = read(path)
    verify(OUT, result["review_sha256"])
    assert len(result["trials"]) == 12
    labels = terminal_labels(folder, sessions)
    assert {row["trial_id"]: row["label"] for row in result["trials"]} == labels
    assert all(result[k] == v for k, v in gate(result["trials"]).items())
    if not result["passed"]:
        assert not any((OUT / name).exists() for name in ("precommit.json", "deep_train", "dev_deep", "prepickup", "models"))


def test_exclusive_seals(tmp_path):
    path = tmp_path / "receipt.json"
    write(path, {"issued": 1})
    with pytest.raises(FileExistsError):
        write(path, {"issued": 2})
    assert read(path)["issued"] == 1


def test_prior_v2_checksums():
    verify_v2()


def test_expanded_schedules_and_review():
    from training.guide_reversal.review import arrival_labels
    from .protocol import pickup_design

    path = OUT / "precommit.json"
    if not path.exists():
        pytest.skip("Expanded data were not authorized")
    receipt = read(path)
    verify(ROOT, receipt["sources"])
    verify(OUT, receipt["outputs"])
    smoke = load_stage("smoke")[2]
    grid = read(OUT / "prepickup_eval.json")
    assert grid == pickup_design()
    assert len(grid["scenes"]) == 24 and sum(len(s["branches"]) for s in grid["scenes"]) == 72
    plans = {"smoke": smoke}
    folds = read(OUT / "splits.json")
    assert [len(folds[k]) for k in ("original_train", "original_development", "existing_24_35_train",
                                    "v2_extra_train", "v2_dev_4hold", "deep_train", "dev_deep")] == [
        96, 48, 64, 32, 32, 32, 16
    ]
    assert len(set().union(*folds.values())) == sum(map(len, folds.values()))
    for stage, n in (("deep_train", 32), ("dev_deep", 16)):
        folder, manifest, sessions = load_stage(stage)
        plans[stage] = sessions
        assert manifest["count"] == n
        completed(folder, sessions)
        assert len(arrival_labels(folder)) == n // 2
        assert set(terminal_labels(folder, sessions)) == set(folds[stage])
    disjoint(plans, grid, read(OUT / "results/smoke.json")["deep_z_m"])


def test_frozen_downstream_and_nest_ties():
    from .common import SEEDS
    from .fit_downstream import ARMS, BATCH_SIZES, CONTROL, MAIN, STEPS, TRAIN_FOLDS

    path = OUT / "models/downstream-seal.json"
    if not path.exists():
        pytest.skip("Downstream fits were not reached")
    verify(OUT, read(path))
    verify(ROOT, read(OUT / "models/fit-sources.json"))
    folds = read(OUT / "splits.json")
    allowed = [set(folds[k]) for k in TRAIN_FOLDS]
    for seed in SEEDS:
        same_base = None
        draws = read(OUT / "models" / f"seed-{seed}-draws.json")
        assert len(draws) == 600
        assert all(tuple(map(len, step)) == BATCH_SIZES and all(set(part) <= source for part, source in
                   zip(step, allowed, strict=True)) for step in draws)
        for arm in ARMS:
            row = read(OUT / "models" / arm / f"seed-{seed}.json")
            before, after = row["frozen_before"], row["frozen_after"]
            assert before == after
            base = {k: v for k, v in before.items() if k.startswith("base_model.")}
            assert base and (same_base is None or base == same_base)
            same_base = base
            if arm in (CONTROL, "nest-only"):
                assert any(k.startswith("reader.") for k in before)
            if arm == "nest-only":
                assert tuple(v["step"] for v in row["validation"]) == STEPS
                for v in row["validation"]:
                    assert all(margin == 0 for block in v["nominal_blocks"] + v["deep_blocks"]
                               for margin in block["margins"].values())


def test_frozen_adapter_and_pairing():
    from .common import SEEDS, digest
    import torch

    path = OUT / "models/adapter-seal.json"
    if not path.exists():
        pytest.skip("Adapter fits were not reached")
    verify(OUT, read(path)["outputs"])
    verify(ROOT, read(path)["sources"])
    rows = read(OUT / "results/adapter-val.json")
    for seed in SEEDS:
        row = rows["seeds"][str(seed)]
        frozen = row["frozen_before"]
        assert frozen == row["frozen_after"] and len(row["trials"]) == 36
        assert all(any(k.startswith(name + ".") for k in frozen) for name in ("base_model", "reader"))
        assert set(row["stop_close"]) == {"-12:12", "12:32"}
        folder = OUT / "models/rvq-v3"
        payload = torch.load(folder / f"adapter-seed-{seed}.pt", map_location="cpu", weights_only=True)
        assert payload["reader_checkpoint_sha256"] == digest(folder / f"seed-{seed}.pt")


def test_pickup_single_use_and_chronology():
    from .common import digest
    from .pickup_policy import DEST, METHODS, checked_receipts

    result = OUT / "results/prepickup.json"
    if not result.exists():
        pytest.skip("Pre-pickup scoring was not reached")
    manifest = checked_receipts()
    outcome = read(result)
    seal = DEST / "decisions.sha256.json"
    seal_time = seal.stat().st_mtime_ns
    assert digest(seal) == outcome["decisions_sha256"]
    assert (DEST / "decisions-issued.json").stat().st_mtime_ns <= seal_time
    decisions = read(DEST / "decisions.json")
    jobs = []
    for scene in manifest["scenes"]:
        for rows in decisions[scene["scene_id"]]["seeds"].values():
            assert set(rows["choices"]["weighted"]) == set(METHODS)
        for tid in scene["branches"].values():
            jobs.append({"trial_id": tid})
            for attempt in (DEST / "audit/attempts" / tid).glob("*/start.json"):
                assert seal_time <= attempt.stat().st_mtime_ns
                assert read(attempt)["decisions_sha256"] == outcome["decisions_sha256"]
    review = DEST / "scoring/review-receipt.json"
    assert (DEST / "scoring-issued.json").stat().st_mtime_ns <= review.stat().st_mtime_ns
    assert digest(review) == outcome["review_receipt_sha256"]
    assert len(terminal_labels(DEST, [{"jobs": jobs}])) == 72
