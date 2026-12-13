"""CPU parity and identity faults using only training sensors and sealed weights."""
import json

import pytest
import torch

from training.fixture_b_zeroshot.diagnose_archived import arrival_batch
from training.revision_study import registry
from training.revision_study.teacher_cache import TeacherCache
from training.world_model.dataset import _load_rgb


@pytest.fixture(scope="module")
def observations():
    # A recorded preparation supplies both views for a pure scoring parity
    # test. This is not an eligible pickup pairing or a learner example.
    splits = json.loads((registry.ROOT / registry.V3 / "splits.json").read_text())
    trial = splits["original_train"][0]
    folder = registry.ROOT / "outputs/pool-b-fixture-a-v1/trials" / trial
    wrist, fingers = arrival_batch([folder])
    nest = torch.from_numpy(_load_rgb(folder / "prepickup-nest-crop.png")).unsqueeze(0)
    return f"original/{trial}", wrist, fingers, nest


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_recorded_parity(seed, observations):
    rng = torch.random.get_rng_state()
    teacher = registry.load_teacher(seed)
    assert torch.equal(rng, torch.random.get_rng_state())
    trial, wrist, fingers, nest = observations
    cache = TeacherCache(teacher)
    code, logit = cache.query(trial, trial, wrist.requires_grad_(), fingers, nest, "canonical")
    with torch.no_grad():
        measured = teacher.reader(wrist, fingers)
        features = teacher.head.fixture(nest)
        explicit = teacher.head.scorer(measured, features).flatten()
    assert torch.equal(code, measured) and torch.equal(logit, explicit)
    assert code.shape == (1, 4) and logit.shape == (1,)
    assert not code.requires_grad and not logit.requires_grad
    assert teacher.seed == seed and len(teacher.digest) == 64
    teacher.assert_frozen()


def test_cache(observations):
    trial, wrist, fingers, nest = observations
    cache = TeacherCache(registry.load_teacher(0))
    args = [trial, trial, wrist, fingers, nest, "canonical"]
    code, logit = cache.query(*args)
    expected = code.clone(), logit.clone()
    code.fill_(float("nan"))
    logit.fill_(float("nan"))
    assert all(torch.equal(x, y) for x, y in zip(cache.query(*args), expected))
    for index, value in enumerate(("hand-2", "nest-2", 1 - wrist, fingers * 0.5, 1 - nest, "aug/7")):
        changed = args.copy()
        changed[index] = value
        cache.query(*changed)
    assert (cache.queries, cache.hits, cache.misses) == (8, 1, 7)
    cache.teacher = registry.load_teacher(1)
    cache.query(*args)
    assert cache.misses == 8
    cache.teacher.head.scorer.train()
    with pytest.raises(RuntimeError, match="evaluation mode"):
        cache.query(*args)
    cache.teacher.head.eval()
    next(cache.teacher.head.parameters()).add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        cache.query(*args)


@pytest.mark.parametrize("seed", [-1, 3, True, 1.0])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        registry.load_teacher(seed)


@pytest.mark.parametrize("file, field, value", [
    ("bundle.pt", "seed", 1),
    ("seed-0.pt", "arm", "vq-v3-frozen-r"),
    ("seed-0.pt", "seed", 2),
    ("seed-0.pt", "base_bundle_sha256", "invalid"),
    ("adapter-seed-2.pt", "seed", 0),
    ("adapter-seed-0.pt", "reader_checkpoint_sha256", "invalid"),
    ("adapter-seed-0.pt", "base_bundle_sha256", "invalid"),
])
def test_pairing(monkeypatch, file, field, value):
    load = registry._load

    def wrong_metadata(path):
        data = load(path)
        if path.name == file:
            data[field] = value
        return data

    monkeypatch.setattr(registry, "_load", wrong_metadata)
    with pytest.raises(ValueError, match="pairing"):
        registry.load_teacher(0)


def test_v2_adapter_rejected(monkeypatch):
    load = registry._load

    def wrong_adapter(path):
        if path.name == "adapter-seed-0.pt":
            path = registry.ROOT / "outputs/breakaway-hold-repair-v2/models/rvq" / path.name
        return load(path)

    monkeypatch.setattr(registry, "_load", wrong_adapter)
    with pytest.raises(ValueError, match="adapter pairing"):
        registry.load_teacher(0)


def test_broken_seal(monkeypatch):
    monkeypatch.setitem(registry._PINS, f"{registry.V3}/models/adapter-seal.json", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        registry.load_teacher(0)


def test_batch_deduplication_and_singleton_parity(observations):
    trial, wrist, fingers, nest = observations
    teacher = registry.load_teacher(0)
    cache, single = TeacherCache(teacher), TeacherCache(teacher)
    ids = [trial, "other", trial]
    views = torch.cat([nest, 1 - nest, nest])
    hands = wrist.expand(3, -1, -1, -1)
    histories = fingers.expand(3, -1, -1)
    args = ([trial] * 3, ids, hands, histories, views, "canonical")
    actual = cache.query_many(*args)
    expected = [single.query(trial, key, wrist, fingers, views[i:i+1], "canonical")
                for i, key in enumerate(ids)]
    for batch, rows in zip(actual, zip(*expected)):
        torch.testing.assert_close(batch, torch.cat(rows), rtol=0, atol=1e-5)
    assert (cache.queries, cache.hits, cache.misses) == (3, 1, 2)
    cache.query_many(*args)
    assert (cache.queries, cache.hits, cache.misses) == (6, 4, 2)
    with pytest.raises(ValueError):
        cache.query_many([trial], ids, hands, histories, views, "canonical")
    assert cache.queries == 6
