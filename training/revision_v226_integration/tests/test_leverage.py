import torch
import pytest
from training.revision_v22.contracts import PANEL
from training.revision_v22.decision import Option
from training.revision_v226_integration.leverage import leverage, extremes, verdict


def test_reachable_and_unreachable_gaps_and_alias():
    a, b = tuple(Option("GRASP", p) for p in PANEL[:2])
    # Both actions accessible, original scores can be reversed on the same support.
    r = leverage((a, b), [0.2, 0.5], [0.8, 0.5], [0.32, 0.5], [0.68, 0.5])
    assert r["feasible"] and r["switched"]
    assert not leverage((a, b), [0.5, 0.1], [0.6, 0.5], [0.6, 0.1], [0.5, 0.5])["feasible"]
    assert leverage((b, a), [0.5, 0.1], [0.6, 0.5], [0.6, 0.1], [0.5, 0.5])["feasible"]
    assert leverage((a, b), [0.1, None], [0.5, None], [0.2, None], [0.4, None])["feasible"] is None
    with pytest.raises(ValueError):
        leverage((a, b), [0.1, None], [0.5, 0.3], [0.2, None], [0.4, None])
    old = dict(eligible=8, matching_labels=8, same_gain=True)
    access = {k: dict(evaluated=8) for k in ("restricted", "shuffled", "scene", "old_detail")}
    t = dict(multiple=3, possible=2, changed_by_refinement=1, independent_outcomes=True)
    assert "old_detail_sufficient" in verdict(old, access, t)["holds"]
    assert verdict(dict(old, matching_labels=2, same_gain=False), access, t)["eligible_for_review"]
    assert not verdict(dict(old, matching_labels=2, same_gain=False), access, t)["discovery_claim"]


def test_unsupported_atom_excluded_and_closed_form_matches_enumeration():
    q = torch.tensor([[[0.7, 0.7], [0.9, 0.1]], [[0.1, 0.1], [1.0, 1.0]]])
    support = torch.tensor([[True, True], [True, False]])
    low, high = extremes(q, support)
    assert low.tolist() == [[0, 1], [1, 0]] and high.tolist() == [[1, 0], [1, 0]]
    with pytest.raises(ValueError):
        extremes(q, torch.zeros_like(support))
    backed = lambda z: 0.2 * z + 0.6 * max(0.4 * z + 0.22, 0.91 * z + 0.001)

    def run(prob):
        return backed(float((torch.tensor([0.6, 0.4]) * (prob * q.prod(-1)).sum(-1)).sum()))

    for step in torch.linspace(0, 1, 101):
        t = low * step + high * (1 - step)
        assert run(low) - 1.0e-6 <= run(t) <= run(high) + 1.0e-6
