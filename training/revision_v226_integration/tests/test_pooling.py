import torch
import pytest
from training.revision_v226_integration.pooling import Partition, migrate
from training.world_model.models_v21 import Place21


def test_partition_both_neutral_and_non_neutral():
    torch.manual_seed(557)
    p = Partition()
    x, h, z = torch.randn(3, 384, 64), torch.randn(3, 4, 64), torch.randn(3, 4, 32)
    pooled, w = p(x, h, z)
    assert torch.equal(pooled, x.mean(1))
    assert torch.equal(w, torch.ones_like(w))
    gradient = torch.autograd.grad(pooled.square().sum(), p.importance.weight)[0]
    with torch.no_grad():
        p.importance.weight.add_(-0.1 * gradient / gradient.norm())
    a, wa = p(x, h, z)
    b, wb = p(x, h.flip(1), z.flip(1))
    assert torch.allclose(a, b, atol=1.0e-6) and torch.allclose(wa, wb, atol=1.0e-6)
    assert not torch.equal(a, pooled) and (wa > 0).all()
    altered, _ = p(x, h.flip(1), z)
    assert not torch.equal(a, altered)
    with pytest.raises(ValueError):
        p(x[:, :10], h, z)


def test_same_old_initial_response_and_locked_future():
    torch.manual_seed(701)
    m = Place21().eval().requires_grad_(False)
    other = migrate(m)
    x = torch.rand(2, 3, 128, 192)
    d = torch.randn(2, 16, 24, 384)
    c = torch.randn(2, 4)
    e = torch.randn(2, 64)
    expected = m.score(c, m.encode_fixture(x, d), e)
    proposed = other.score(c, other.encode_fixture(x, d), e)
    assert torch.allclose(expected, proposed, rtol=0, atol=1.0e-6)
    initial, _ = other.fixture.observe(x, d)
    next_frame, _ = other.fixture.observe(1 - x, -d)
    bound = next_frame.read(initial)[0]
    assert torch.equal(bound[..., :32], initial.address)
    assert torch.equal(bound[..., 32:], next_frame.content)
