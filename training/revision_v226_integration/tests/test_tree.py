from dataclasses import replace
import pytest
import torch

from training.revision_v22.contracts import PANEL
from training.revision_v22.decision import Option
from training.revision_v226_integration.belief import Belief
from training.revision_v226_integration.learning import sample
from training.revision_v226_integration.tree import Candidate, exercise, terminal, software_leaf


def data():
    torch.manual_seed(23)
    m = Belief().eval().requires_grad_(False)
    leaf = software_leaf(m)
    s = m.observe(sample(2, 23).past)
    one = replace(
        s,
        dynamic=s.dynamic[:1],
        intermediate=s.intermediate[:1],
        hidden=s.hidden[:, :1],
        context=s.context[:1],
    )
    t = terminal(
        torch.tensor([0.6, 0.4]),
        torch.tensor([[0.3, 0.7], [1.0, 0.0]]),
        torch.tensor([[True, True], [True, False]]),
        torch.rand(2, 2, 2),
    )
    cs = tuple(Candidate(Option("GRASP", a), torch.randn(64), t, True) for a in PANEL)
    return m, leaf, one, cs


def test_two_step_law():
    m, leaf, s, cs = data()
    r = exercise(m, s, cs, 100, leaf)
    assert r["values"] == exercise(m, s, cs[::-1], 100, leaf)["values"][::-1]
    assert all(len(x["backup"]["alternatives"]) == 2 for x in r["forecasts"])
    assert r["endpoint"] == "release_only"
    assert exercise(m, s, cs, 1, leaf)["skill"] == "ABSTAIN"
    assert (
        exercise(m, s, tuple(replace(c, supported=False) for c in cs), 100, leaf)["index"] is None
    )
    with pytest.raises(ValueError):
        exercise(m, s, cs, 100, None)
    with pytest.raises(ValueError):
        exercise(m, s, cs, 100, replace(leaf, scale=110.0))
    with torch.no_grad():
        next(m.parameters()).add_(1)
    with pytest.raises(ValueError):
        exercise(m, s, cs, 100, leaf)


def test_mass_not_hidden_or_duplicated():
    a = torch.tensor([0.5, 0.5])
    r = torch.tensor([[0.25, 0.75], [1.0, 0.0]])
    q = torch.tensor([[[0.3, 1.0], [0.7, 0.5]], [[0.4, 0.2], [0.0, 0.0]]])
    t = terminal(a, r, r > 0, q)
    assert t.value(2) == pytest.approx(0.5 * (0.25 * 0.3 + 0.75 * 0.7 * 0.5) + 0.5 * 0.4 * 0.2)
    with pytest.raises(ValueError):
        terminal(a, r, r == 1, q)
    with pytest.raises(ValueError):
        t.value(3)
