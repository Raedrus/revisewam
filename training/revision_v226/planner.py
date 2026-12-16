"""Two option transitions on owned predictions. No task IDs, direct logits or arm switches.

Transition probabilities refer to failure, reaching conditional placement,
and reaching another decision. Only residual outcomes are integrated. The
leaf is evaluated only after the second non-terminal transition.
"""

from dataclasses import asdict, dataclass
import math
import torch
from training.revision_v22.contracts import check, digest, serial
from training.revision_v22.decision import Option
from training.revision_v22.registry import sha
from .dispatch import Estimate, choose
from .qualification import require_qualified


def unit(x):
    return type(x) in (int, float) and 0 <= x <= 1


def mass(ps):
    check(
        type(ps) is tuple
        and len(ps) > 0
        and all(unit(p) for p in ps)
        and abs(math.fsum(ps) - 1.0) < 1.0e-6,
        "Invalid exclusive probabilities",
    )


@dataclass(frozen=True, slots=True)
class Prospect:
    """A conditional distribution of real hand representatives. No survival factor."""

    weights: tuple
    factors: tuple
    observed: int = 0

    def __post_init__(self):
        mass(self.weights)
        check(
            type(self.observed) is int
            and 0 <= self.observed <= 2
            and type(self.factors) is tuple
            and len(self.weights) == len(self.factors)
            and all(type(f) is tuple and all(unit(x) for x in f) for f in self.factors),
            "Malformed hold response",
        )

    def value(self, width):
        check(
            0 <= self.observed <= width
            and all(len(f) == width - self.observed for f in self.factors),
            "Endpoint mismatch or already observed outcome counted twice",
        )
        return math.fsum(
            w * math.prod(f) for w, f in zip(self.weights, self.factors, strict=True)
        ) / math.fsum(self.weights)


@dataclass(frozen=True, slots=True)
class Transition:
    ticks: int
    branch: tuple
    terminal: Prospect | None
    continuation: tuple = ()
    leaf: float | None = None

    def __post_init__(self):
        mass(self.branch)
        check(
            len(self.branch) == 3
            and type(self.ticks) is int
            and self.ticks > 0
            and type(self.continuation) is tuple,
            "Invalid macro transition",
        )
        check(
            (type(self.terminal) is Prospect if self.branch[1] > 0 else self.terminal is None),
            "Missing or unreachable placement evidence",
        )
        check(self.leaf is None or unit(self.leaf), "Invalid leaf")


@dataclass(frozen=True, slots=True)
class Offer:
    option: Option
    transition: Transition | None
    veto: str | None = None

    def __post_init__(self):
        check(
            type(self.option) is Option
            and (
                type(self.transition) is Transition
                if self.veto is None
                else type(self.veto) is str and self.veto.strip() and self.transition is None
            ),
            "Undeclared or conflicting option evidence",
        )


class Backup:
    """Evaluate an already imagined tree. It cannot insert another skill."""

    def __init__(self, *, leaf_calibration=None, qualification=None):
        check(leaf_calibration is None or sha(leaf_calibration), "Unbound leaf")
        self.leaf = leaf_calibration
        self.instrument = None if qualification is None else require_qualified(*qualification)
        self.width = 2 if self.instrument is None else 3

    def _edge(self, offer, remaining, depth):
        if offer.veto is not None:
            return None, {"veto": offer.veto}
        t = offer.transition
        _, p_place, p_continue = t.branch
        check(not (t.continuation and t.leaf is not None), "Two continuation sources")
        check(p_continue > 0 or (not t.continuation and t.leaf is None), "Unreachable continuation")
        trace = dict(ticks=t.ticks, branch=t.branch, remaining=remaining, depth=depth)
        if t.ticks > remaining:
            trace["exhausted"] = True
            return 0.0, trace
        q = t.terminal.value(self.width) if t.terminal else 0.0
        child = 0.0
        if p_continue > 0 and remaining > t.ticks:
            if depth == 1:
                check(
                    not t.continuation and self.leaf is not None and t.leaf is not None,
                    "Truncation requires an independently calibrated leaf",
                )
                child = t.leaf
                trace["leaf_calibration"] = self.leaf
            else:
                check(t.continuation and t.leaf is None, "No early shortcut to leaf")
                options = tuple(o.option for o in t.continuation)
                for nxt in options:
                    if nxt.resume:
                        check(
                            (nxt.skill, nxt.intent) == (offer.option.skill, offer.option.intent),
                            "Illegal imagined continuation",
                        )
                values, receipts = zip(
                    *(self._edge(c, remaining - t.ticks, depth - 1) for c in t.continuation)
                )
                i, _ = choose(options, values, [o.veto for o in t.continuation])
                child = 0.0 if i is None else values[i]
                trace.update(selected=i, alternatives=receipts)
        value = (p_place * q + p_continue * child) / math.fsum(t.branch)
        check(unit(value), "Invalid backed-up expectation")
        trace.update(place=q, continuation=child, value=value)
        return value, trace

    def rank(self, offers, remaining):
        check(
            type(remaining) is int
            and remaining > 0
            and type(offers) is tuple
            and offers
            and all(type(o) is Offer for o in offers),
            "Unbound action budget",
        )
        results = []
        for offer in offers:
            value, trace = self._edge(offer, remaining, 2)
            source = asdict(offer)
            results.append(
                Estimate(
                    value,
                    offer.veto,
                    dict(
                        tree=source,
                        backup=trace,
                        instrument=self.instrument,
                        endpoint="qualified_seating" if self.width == 3 else "release_only",
                        source=digest(serial(source)),
                    ),
                )
            )
        index, skill = choose(
            [o.option for o in offers], [r.value for r in results], [r.reason for r in results]
        )
        return index, skill, tuple(results)


def neural_transition(output, index, ticks, terminal, continuation=(), leaf=None):
    """Typed adapter for a single OptionModel batch. The direct logits are never read."""
    raw = output["branch"]
    check(
        raw.ndim == 3
        and raw.shape[0] == 1
        and raw.shape[2] == 3
        and not raw.requires_grad
        and type(index) is int
        and 0 <= index < raw.size(1)
        and raw.isfinite().all(),
        "Missing frozen branch prediction",
    )
    return Transition(
        ticks, tuple(raw[0, index].double().softmax(-1).tolist()), terminal, continuation, leaf
    )


def audit():
    """Positive and negative causal controls on a *synthetic* two-transition tree."""
    from training.revision_v22.planning import OptionModel

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(22601)
        net = OptionModel().eval().requires_grad_(False)
        with torch.no_grad():
            out = net(torch.randn(1, 64), torch.randn(1, 2, 10), torch.randn(1, 2, 64))
    value = Backup(leaf_calibration=digest(b"synthetic leaf only"))
    terminal = Prospect((1.0,), ((0.8, 0.75),))
    place = Option("PLACE")
    carry = Option("CARRY", resume=True)
    stay = Offer(place, Transition(8, (0.0, 1.0, 0.0), terminal))

    def run(success):
        destination = Offer(
            place, Transition(8, (1.0 - success, success, 0.0), Prospect((1.0,), ((1.0, 1.0),)))
        )
        move = Offer(carry, Transition(5, (0.1, 0.0, 0.9), None, (destination,)))
        return value.rank((move, stay), 20)

    good, bad = run(0.95), run(0.45)
    check(good[1] == "CARRY" and bad[1] == "PLACE", "Imagined successor ignored")
    edge = neural_transition(out, 0, 5, terminal, (stay,))
    alt = neural_transition(
        dict(out, direct=torch.full_like(out["direct"], 1.0e9)), 0, 5, terminal, (stay,)
    )
    check(edge == alt, "Direct policy bypass")
    return dict(
        software_only=True,
        high=good[1],
        low=bad[1],
        high_values=[r.value for r in good[2]],
        low_values=[r.value for r in bad[2]],
        direct_invariant=True,
        selected_actor_executed=False,
    )
