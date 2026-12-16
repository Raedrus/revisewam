import torch
import pytest
from dataclasses import replace
from training.revision_v226_integration.belief import (
    Action,
    Stream,
    Belief,
    objective,
    balanced,
    PENALTIES,
)
from training.revision_v226_integration.learning import sample


def test_complete_blind_and_causal():
    e = sample(8, 400)
    for blind in (True, False):
        m = Belief(blind=blind)
        h = m.observe(e.past)
        later = m.observe(e.future, h.hidden)
        both = m.observe(
            Stream(
                torch.cat((e.past.sensors, e.future.sensors), 1),
                torch.cat((e.past.station, e.future.station), 1),
            )
        )
        assert torch.allclose(h.dynamic, both.dynamic[:, :4], atol=1.0e-6)
        assert torch.allclose(later.last, both.last, atol=1.0e-6)
        for a in (
            replace(e.action, effects=e.action.effects.flip(0)),
            replace(e.action, description=e.action.description.flip(0)),
        ):
            x = m.predict(h.last, h.context[:, -1], e.action)
            y = m.predict(h.last, h.context[:, -1], a)
            assert torch.equal(x.successor, y.successor) == blind
            assert torch.equal(x.branch, y.branch) == blind
            assert torch.equal(x.remaining, y.remaining) == blind
        changed = m.observe(replace(e.past, station=-e.past.station))
        assert torch.equal(h.last, changed.last) and not torch.equal(h.context, changed.context)


def test_masks_and_shift():
    p = sample(8, 401)
    m = Belief()
    ok = torch.ones(len(p.owner), dtype=torch.bool)
    ok[:2] = False

    def terms(data, penalty):
        return objective(
            m,
            data.past,
            data.action,
            data.future,
            data.owner,
            ok,
            penalty=penalty,
            coefficient=0.01,
            branches=data.branches,
            eligible=data.eligible,
            duration=data.duration,
            continuation=data.continuation,
        )

    t = terms(p, "both")
    x = p.future.sensors.clone()
    x[:2].add_(500)
    u = terms(replace(p, future=replace(p.future, sensors=x)), "both")
    assert all(torch.equal(t[k], u[k]) for k in t)
    for name in PENALTIES:
        m.zero_grad()
        loss = sum(terms(p, name).values())
        loss.backward()
        assert torch.isfinite(loss)
        assert all(
            any(q.grad is not None and q.grad.abs().max() > 0 for q in layer.parameters())
            for layer in (m.encoder, m.recurrent, m.static, m.world)
        )
    with pytest.raises(ValueError):
        terms(replace(p, continuation=p.continuation.nan_to_num()), "plain")
    with pytest.raises(ValueError):
        terms(
            replace(
                p,
                action=Action(
                    p.action.description.expand(-1, 2, -1), p.action.effects.expand(-1, 2, -1)
                ),
            ),
            "both",
        )
    with pytest.raises(ValueError):
        m.penalty(m.observe(p.future), "both")
    with pytest.raises(ValueError):
        replace(p.past, sensors=p.past.sensors.clone().requires_grad_())
    assert (
        balanced(
            torch.tensor([1.0, 1.0, 0.0]), torch.tensor([0, 0, 1]), torch.ones(3, dtype=torch.bool)
        )
        == 0.5
    )


def test_action_axis_permutation_and_no_mutation():
    p = sample(8, 402)
    m = Belief().eval()
    s = m.observe(p.past)
    start = s.hidden.clone()
    for order in ((0, 1), (1, 0)):
        a = Action(
            p.action.description.view(8, 2, 10)[:, order], p.action.effects.view(8, 2, 64)[:, order]
        )
        result = m.predict(s.last[::2], s.context[::2, -1], a)
        if order[0] == 0:
            original = result
        else:
            assert torch.equal(result.successor, original.successor.flip(1))
    assert torch.equal(s.hidden, start)


def test_seven_offers_are_bit_exact_in_all_positions_and_alone():
    torch.manual_seed(81)
    state, context = torch.randn(1, 64), torch.randn(1, 32)
    m = Belief().eval()
    x, y = torch.randn(1, 7, 10), torch.randn(1, 7, 64)
    ref = m.predict(state, context, Action(x, y))
    for indices in (list(reversed(range(7))), [4], [5, 0, 3], [2, 4, 1, 3, 6, 5, 0]):
        p = m.predict(state, context, Action(x[:, indices], y[:, indices]))
        for attr in p.__dataclass_fields__:
            assert torch.equal(getattr(p, attr), getattr(ref, attr)[:, indices])
