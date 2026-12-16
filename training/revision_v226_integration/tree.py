"""Two predicted option transitions, using the existing 2.2.6 backup.

The only materialized calibration here is mathematical and cannot authorize a
live observation. This module has no command writer. No ranker preference or
branch outcome is supplied by the harness in the backup.
"""

from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F

from training.revision_v2.contracts import check, digest, serial, TICKS
from training.revision_v21.relabel import fingerprint
from training.revision_v22.archive import signature
from training.revision_v22.planning import describe
from training.revision_v22.decision import Option
from training.revision_v22.revision import distribution, probability
from training.revision_v226.planner import Backup, Transition, Offer, Prospect
from training.revision_v226.dispatch import choose
from .belief import Action, Belief, State
from .learning import sample
from .diagnosis import verify


@dataclass(frozen=True, slots=True)
class TestLeaf:
    __test__ = False
    model: str
    scale: float
    bias: float
    eligible: int
    source: str
    receipt: str

    def verify(self, model):
        check(
            self.model == fingerprint(model)
            and self.receipt
            == digest(
                serial(
                    [
                        "artificial-only",
                        self.model,
                        self.source,
                        self.scale,
                        self.bias,
                        self.eligible,
                    ]
                )
            ),
            "Changed or detached leaf",
        )


def software_leaf(model):
    """Fixed quadratic-penalty logistic calibration on different generated groups."""
    verify()
    check(
        type(model) is Belief
        and not model.training
        and not any(p.requires_grad for p in model.parameters()),
        "Unsealed transition",
    )
    batch = sample(32, 22811, offset=10000)
    with torch.no_grad():
        s = model.observe(batch.past)
        v = model.predict(s.last, s.context[:, -1], batch.action).remaining[:, 0]
        ok = batch.continuation.isfinite()
        y = batch.continuation[ok].double()
        check(
            len(y.unique()) == 2 and len(batch.owner.unique()) == 32,
            "Missing synthetic calibration classes",
        )
        x = torch.stack((v[ok].double(), torch.ones_like(y)), 1)
        _, idx, count = batch.owner[ok].unique(return_inverse=True, return_counts=True)
        weights = 1.0 / count[idx].double()
        prior = x.new_tensor([1.0, 0.0])
        beta = prior.clone()
        for _ in range(12):
            p = (x @ beta).sigmoid()
            g = x.T @ (weights * (p - y)) + (beta - prior)
            h = x.T @ ((weights * p * (1 - p))[:, None] * x) + torch.eye(2, dtype=x.dtype)
            beta = beta - torch.linalg.solve(h, g)
        a, b = beta.tolist()
        check(math.isfinite(a) and math.isfinite(b), "Invalid leaf fit")
    m = fingerprint(model)
    source = batch.identity()
    return TestLeaf(
        m, a, b, len(y), source, digest(serial(["artificial-only", m, source, a, b, len(y)]))
    )


def terminal(coarse, refinement, support, conditional, *, observed=0):
    """An integrated Prospect without a second survival or direct-action term."""
    distribution(coarse)
    distribution(refinement)
    probability(conditional)
    check(
        coarse.ndim == 1
        and refinement.ndim == 2
        and refinement.shape[:1] == coarse.shape
        and conditional.ndim == 3
        and conditional.shape[:2] == support.shape == refinement.shape
        and support.dtype == torch.bool
        and not any(t.requires_grad for t in (coarse, refinement, conditional))
        and (refinement[~support] == 0.0).all(),
        "Unbound atoms or unsupported forecast mass",
    )
    weights = (coarse[:, None].double() * refinement.double())[support]
    factors = conditional[support]
    return Prospect(tuple(weights.tolist()), tuple(map(tuple, factors.tolist())), observed)


def _branches(out, i):
    return tuple(out.branch[0, i].double().softmax(-1).tolist())


def _time(out, i):
    return math.ceil(float(out.duration[0, i]))


@dataclass(frozen=True, slots=True)
class Candidate:
    option: Option
    effects: torch.Tensor
    terminal: Prospect
    supported: bool

    def __post_init__(self):
        check(
            type(self.option) is Option
            and type(self.terminal) is Prospect
            and type(self.supported) is bool
            and self.effects.shape == (64,)
            and self.effects.dtype == torch.float32
            and not self.effects.requires_grad
            and torch.isfinite(self.effects).all(),
            "Unverified candidate",
        )


def _step(model, z, context, options, effects, remaining):
    desc = describe(options, remaining, sum(TICKS), z.device)
    return model.predict(z, context, Action(desc[None], effects[None]))


def _independent(offer, remaining, leaf):
    """Scalar reconstruction. This fixture integrates every terminal factor."""
    if offer.veto is not None:
        return None
    x = offer.transition
    if x.ticks > remaining:
        return 0.0
    q = x.terminal
    factor = math.fsum(
        w * math.prod(f) for w, f in zip(q.weights, q.factors, strict=True)
    ) / math.fsum(q.weights)
    after = remaining - x.ticks
    child = 0.0
    if after > 0:
        if x.continuation:
            child = max(
                [0.0]
                + [
                    value
                    for o in x.continuation
                    if (value := _independent(o, after, leaf)) is not None
                ]
            )
        elif x.leaf is not None:
            child = x.leaf
    return (x.branch[1] * factor + x.branch[2] * child) / math.fsum(x.branch)


@torch.no_grad()
def exercise(model, state, candidates, remaining, calibration, *, qualification=None):
    """Synthetic capability premise. No ordinary skill support is inferred here.

    The future options are a declared test menu, both using the same predicted
    hold and the same hidden successor as their input effect proxy. Their
    action descriptors differ. This is not a calibrated physical transition.
    """
    check(
        type(state) is State
        and type(model) is Belief
        and not model.training
        and not any(p.requires_grad for p in model.parameters())
        and type(calibration) is TestLeaf
        and type(candidates) is tuple
        and len(candidates) > 0
        and all(type(x) is Candidate for x in candidates)
        and type(remaining) is int
        and 0 < remaining <= sum(TICKS),
        "Missing software conditions",
    )
    calibration.verify(model)
    planner = Backup(leaf_calibration=calibration.receipt, qualification=qualification)
    options = tuple(x.option for x in candidates)
    ctx = state.context[:, -1]
    before = signature(state.dynamic, state.hidden, ctx)
    first = _step(
        model, state.last, ctx, options, torch.stack([x.effects for x in candidates]), remaining
    )
    offers = []
    for i, candidate in enumerate(candidates):
        opt = candidate.option
        if not candidate.supported:
            offers.append(Offer(opt, None, "outside_support"))
            continue
        ticks = _time(first, i)
        children = []
        if ticks < remaining:
            successor = first.successor[:, i]
            nxt = tuple(Option(skill, resume=skill == opt.skill) for skill in ("CARRY", "PLACE"))
            second = _step(
                model, successor, ctx, nxt, successor.expand(len(nxt), -1), remaining - ticks
            )
            for j, o in enumerate(nxt):
                logit = float(second.remaining[0, j])
                value = float(
                    torch.sigmoid(
                        torch.tensor(
                            calibration.scale * logit + calibration.bias, dtype=torch.float64
                        )
                    )
                )
                children.append(
                    Offer(
                        o,
                        Transition(
                            _time(second, j), _branches(second, j), candidate.terminal, leaf=value
                        ),
                    )
                )
        offers.append(
            Offer(opt, Transition(ticks, _branches(first, i), candidate.terminal, tuple(children)))
        )
    ix, skill, estimates = planner.rank(tuple(offers), remaining)
    scores = [_independent(o, remaining, calibration) for o in offers]
    check(
        all(row.value == score for score, row in zip(scores, estimates, strict=True))
        and (ix, skill) == choose(options, scores, [o.veto for o in offers])
        and before == signature(state.dynamic, state.hidden, ctx),
        "Unexplained value or live memory mutation",
    )
    return dict(
        index=ix,
        skill=skill,
        values=scores,
        endpoint=estimates[0].forecast.get("endpoint", "unavailable"),
        root=signature(first.successor, first.duration, first.branch),
        forecasts=[x.forecast for x in estimates],
        attempted_motion=False,
        scope="only generated option inputs, hypothetical availability, no calibrated physical skill",
    )
