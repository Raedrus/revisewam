"""Integration checks for the completed portions of the on-disk run."""
import json

import pytest

from training.guide_reversal.review import arrival_labels, terminal_labels
from training.guide_reversal.protocol import frozen_inputs

from .common import A, ARCHIVE, KNOWN, OUT, ROOT, SEEDS, V1, digest, read, verify, write
from .pickup_policy import DEST, checked_receipts
from .protocol import STAGES, disjoint, evidence, load_stage


def test_manifests_and_disjointness():
    pre = read(OUT / "precommit.json")
    verify(OUT, pre["outputs"])
    verify(ROOT, pre["sources"])
    sessions = {stage: load_stage(stage)[2] for stage in STAGES}
    assert all(sum(len(s["jobs"]) for s in seq) == 32 for seq in sessions.values())
    grid = read(OUT / "prepickup_eval.json")
    assert len(grid["scenes"]) == 24
    assert sum(len(scene["branches"]) for scene in grid["scenes"]) == grid["count"] == 72
    disjoint(sessions, grid)
    splits = read(OUT / "splits.json")
    previous = read(KNOWN / "splits.json")
    assert splits["original_train"] == previous["original_train"]
    assert splits["original_development"] == previous["original_development"]
    assert splits["existing_24_35_train"] == previous["new_train"]


def test_prepared_receipts():
    for stage in STAGES:
        folder, _, sessions = load_stage(stage)
        result_path = OUT / "results" / f"{stage}.json"
        if not result_path.exists():
            pytest.skip("Prepared result was not reached")
        verify(folder, read(result_path)["receipts"])
        assert len(arrival_labels(folder)) == 16
        assert len(terminal_labels(folder, sessions)) == 32


def test_downstream_controls_and_draws():
    if not (OUT / "models/downstream-seal.json").exists():
        pytest.skip("Downstream training was not reached")
    verify(OUT, read(OUT / "models/downstream-seal.json"))
    splits = read(OUT / "splits.json")
    allowed = [set(splits[k]) for k in ("original_train", "existing_24_35_train", "extra_train")]
    for seed in SEEDS:
        draws = read(OUT / "models" / f"seed-{seed}-draws.json")
        assert len(draws) == 600
        for draw in draws:
            assert list(map(len, draw)) == [8, 4, 4]
            assert all(set(part) <= source for part, source in zip(draw, allowed, strict=True))
        for arm in ("rvq", "vq-expanded", "nest-only"):
            run = read(OUT / "models" / arm / f"seed-{seed}.json")
            before, after = run["frozen_before"], run["frozen_after"]
            assert before == after and any(k.startswith("base_model.") for k in before)
            assert any(k.startswith("adapter.") for k in before)
            if arm != "rvq":
                assert all(before[key] == after[key] == value for key, value in run["initial_reader"].items())
            if arm == "nest-only":
                assert [item["step"] for item in run["validation"]] == list(range(0, 601, 50))
                for item in run["validation"]:
                    assert all(margin == 0.0 for block in item["blocks"] for margin in block["margins"].values())


def test_adapter_freeze():
    path = OUT / "results/adapter-val.json"
    if not path.exists():
        pytest.skip("Adapter training was not reached")
    seal = read(OUT / "models/adapter-seal.json")
    verify(OUT, seal["outputs"])
    verify(ROOT, seal["sources"])
    for seed in read(path)["seeds"].values():
        before, after = seed["frozen_before"], seed["frozen_after"]
        assert before == after
        assert all(any(k.startswith(name + ".") for k in before) for name in ("reader", "base_model"))
        assert len(seed["trials"]) == 36


def test_seal_issuance_is_exclusive(tmp_path):
    target = tmp_path / "receipt.json"
    write(target, {"first": True})
    with pytest.raises(FileExistsError):
        write(target, {"second": True})
    assert json.loads(target.read_text()) == {"first": True}


def test_pickup_seals_and_blind_labels():
    result = OUT / "results/prepickup.json"
    if not result.exists():
        pytest.skip("Paired pre-pickup scoring was not reached")
    manifest = checked_receipts()
    outcome = read(result)
    seal_path = DEST / "decisions.sha256.json"
    seal_time = seal_path.stat().st_mtime_ns
    assert digest(seal_path) == outcome["decisions_sha256"]
    assert (DEST / "decisions-issued.json").stat().st_mtime_ns <= seal_time
    jobs = []
    for scene in manifest["scenes"]:
        for trial in scene["branches"].values():
            folder = DEST / "audit/attempts" / trial
            jobs.append({"trial_id": trial})
            for attempt in folder.glob("*/start.json"):
                assert seal_time <= attempt.stat().st_mtime_ns
                assert read(attempt)["decisions_sha256"] == outcome["decisions_sha256"]
    review = DEST / "scoring/review-receipt.json"
    assert (DEST / "scoring-issued.json").stat().st_mtime_ns <= review.stat().st_mtime_ns
    assert digest(review) == outcome["review_receipt_sha256"]
    assert len(terminal_labels(DEST, [{"jobs": jobs}])) == 72


def test_prior_artifact_seals():
    evidence()
    frozen_inputs()
    guide = ROOT / "outputs/guide-reversal-v1"
    for root, key in ((guide, "code_sha256"), (KNOWN, "source_sha256")):
        receipt = read(root / "results/final-verification.json")
        verify(ROOT, receipt[key])
        verify(root, receipt["result_sha256"])
    verify(ARCHIVE, read(ARCHIVE / "decisions.sha256.json"))
    verify(ARCHIVE, read(ARCHIVE / "terminal-input.sha256.json"))
    transfers = ROOT / "outputs/sealed-transfer-v1"
    verify(ROOT, read(transfers / "freeze.json"))
    verify(transfers, read(transfers / "decisions.sha256.json"))
    for name in ("manifest.sha256", "data.sha256"):
        verify(A, {file: sha for sha, file in
                   (line.split(maxsplit=1) for line in (A / name).read_text().splitlines())})
    assert (V1 / "results/smoke.json").is_file()
