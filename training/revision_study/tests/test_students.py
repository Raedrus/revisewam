"""Synthetic CPU checks. No archived observations or model weights are needed."""

import pytest
import torch
from torch.nn import functional as F

from training.revision_study.objectives import direct_loss, structured_loss
from training.revision_study.students import make_student, parameter_counts


@pytest.fixture
def batch():
    # Keep these tiny CPU checks independent of the fit's RNG and thread budget.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(23)
            yield dict(
                ws_pickup=torch.rand(2, 3, 128, 128),
                wr_start=torch.rand(2, 3, 128, 128),
                q_start=torch.randn(2, 9),
                z0=torch.randn(2, 64, requires_grad=True),
                z_lift=torch.randn(2, 64, requires_grad=True),
                command=torch.tensor([[-0.3], [0.3]]),
                goal=torch.randn(2, 3),
            )
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("arm,count", [("structured", 495604), ("direct", 495633), ("direct_aux", 495933)])
def test_student_update_and_cutoff(batch, arm, count):
    student = make_student(arm)
    assert parameter_counts(student) == {"trainable": count, "total": count}
    assert abs(count / 495604 - 1) < 0.001
    nest = torch.rand_like(batch["ws_pickup"]) if arm != "structured" else None
    c_arr, c_lift = (torch.randn(2, 4, requires_grad=True) for _ in range(2))
    observed_z = torch.randn(2, 64, requires_grad=True)
    target = torch.tensor([[0.13], [0.84]], requires_grad=True)
    with pytest.raises(TypeError):
        student(**batch, nest=nest, z_lift_obs=observed_z)
    with pytest.raises(ValueError, match="nest"):
        student(**batch, nest=batch["ws_pickup"] if nest is None else None)

    out = student(**batch, nest=nest)
    losses = []
    if arm != "direct":
        assert out["c_arr_hat"].shape == out["c_lift_hat"].shape == (2, 4)
        obs = student.observed_lift(c_lift, observed_z, batch["goal"])
        assert obs.shape == (2, 4)
        losses.append(structured_loss(out, c_arr, c_lift, obs))
    else:
        assert set(out) == {"logit"}
        with pytest.raises(RuntimeError):
            student.observed_lift(c_lift, observed_z, batch["goal"])
    if arm != "structured":
        assert out["logit"].shape == (2, 1)
        losses.append(direct_loss(out["logit"], target))

    before = {name: p.detach().clone() for name, p in student.named_parameters()}
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.001, weight_decay=0)
    sum(losses).backward()
    for name, p in student.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0, name
    optimizer.step()
    for name, p in student.named_parameters():
        assert not torch.equal(before[name], p), name
    for frozen in (batch["z0"], batch["z_lift"], c_arr, c_lift, observed_z, target):
        assert frozen.grad is None

    student.eval()
    with pytest.raises(RuntimeError):
        student.observed_lift(c_lift, observed_z, batch["goal"])
    result = student(**batch, nest=nest)
    if arm == "structured":
        ref = student.adapter.rollout(*batch.values())
        assert set(result) == {"c_lift_hat", "c_arr_hat"}
        for key, value in result.items():
            torch.testing.assert_close(value, ref[key])
    else:
        assert set(result) == {"logit"}
        assert not torch.equal(result["logit"], student(**batch, nest=1 - nest)["logit"])


def test_auxiliary_boundaries(batch):
    student = make_student("direct_aux")
    nest = torch.rand_like(batch["ws_pickup"])
    out = student(**batch, nest=nest)
    other = student(**batch, nest=1 - nest)
    for key in ("c_lift_hat", "c_arr_hat"):
        torch.testing.assert_close(out[key], other[key], rtol=0, atol=0)
    out["c_arr_hat"].square().sum().backward()
    assert student.grasp[0].weight.grad is not None
    assert student.carry[0].weight.grad is not None
    assert all(p.grad is None for p in student.nest_enc.parameters())
    student.zero_grad(set_to_none=True)
    student.eval()
    student(**batch, nest=nest)["logit"].sum().backward()
    for module in (student.lift_head, student.arr_head, student.obs_delta, student.obs_norm):
        assert all(p.grad is None for p in module.parameters())


def test_objective_reference_and_rejections(batch):
    a, l, o, a_hat, l_hat = torch.randn(5, 2, 4)

    def distance(x, y):
        return (x - y).square().mean() + 0.5 * (1 - F.cosine_similarity(x, y)).mean()

    out = {"c_arr_hat": a_hat, "c_lift_hat": l_hat}
    torch.testing.assert_close(structured_loss(out, a, l, o),
                               distance(a_hat, a) + 0.25 * distance(l_hat, l) + 0.50 * distance(o, a))
    with pytest.raises(ValueError):
        structured_loss(out, a[:1], l, o)
    x = torch.tensor([[-2.0], [1.5]])
    p = torch.tensor([[0.2], [0.75]])
    torch.testing.assert_close(direct_loss(x, p), -(p * F.logsigmoid(x) + (1 - p) * F.logsigmoid(-x)).mean())
    for invalid in (p.flatten(), p + 1, p * float("nan")):
        with pytest.raises(ValueError):
            direct_loss(x, invalid)
    with pytest.raises(ValueError):
        make_student("unknown")
