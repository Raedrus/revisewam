import pytest
import torch
from training.world_model.models_v21 import Place21
from training.revision_v21.relabel import fingerprint
from training.revision_v226_integration.fixture import Track, convert


def module():
    torch.manual_seed(81)
    m = Place21().eval().requires_grad_(False)
    before = fingerprint(m)
    a = convert(m)
    assert before == fingerprint(m) and before != fingerprint(a)
    return a


def view(n=1):
    return torch.rand(n, 3, 128, 192), torch.randn(n, 16, 24, 384)


def test_episode_identity_and_immutable_track():
    m = module()
    first, later = view(), view()
    t = Track(m.fixture)
    with pytest.raises(ValueError):
        t.observe(3, *first)
    a, _ = t.observe(0, *first)
    b, _ = t.observe(3, *later)
    c, _ = Track(m.fixture).observe(0, *later)
    assert torch.equal(a[:, :, :32], b[:, :, :32])
    assert torch.equal(b[:, :, 32:], c[:, :, 32:]) and not torch.equal(a, c)
    with pytest.raises(ValueError):
        t.observe(3, *later)
    with torch.no_grad():
        next(m.fixture.parameters()).add_(1)
    with pytest.raises(ValueError):
        t.observe(6, *later)


def test_permutation_and_binding():
    m = module()
    a = m.fixture.observe(*view(3))
    k, g = a.read()
    c = torch.randn(3, 4)
    f = torch.randn(3, 64)
    score = lambda t: m.score(c, (t, g), f)
    assert torch.allclose(score(k), score(k.flip(1)), rtol=1.0e-5, atol=1.0e-6)
    assert not torch.equal(score(k), score(torch.cat([k[:, :, :32].flip(1), k[:, :, 32:]], -1)))
    for bad in (torch.zeros(3, 4, 32), k * float("nan")):
        with pytest.raises(ValueError):
            score(bad)
    assert torch.equal(a.read(a)[0], a.read(mode="refreshed")[0])
    assert not torch.equal(k, a.read(mode="content")[0])


def test_learning_paths_and_no_future_key():
    m = module()
    m.fixture.requires_grad_(True)
    first = m.fixture.observe(*view())
    second = m.fixture.observe(*view())
    k, g = second.read(first)
    a, b = torch.autograd.grad(
        k[..., :32].sum(), (first.address, second.address), allow_unused=True, retain_graph=True
    )
    assert a.abs().sum() > 0 and b is None
    m.score(torch.randn(1, 4), (k, g), torch.randn(1, 64)).sum().backward()
    for mod in (m.fixture.local, m.fixture.project, m.fixture.fine, m.fixture.coarse):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())
    bad = view()
    with pytest.raises(ValueError):
        m.fixture.observe(bad[0].requires_grad_(), bad[1])
