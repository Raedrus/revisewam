"""Budgeted, sensor-only choice of a future information-gathering attempt.

No evaluator access. Hypotheses predict probabilities for the *same* eligible
sensor event. The resulting one-step information value is a design heuristic
for a repeat-supported context, never a label or a physical success estimate.
"""

from dataclasses import dataclass, asdict
import numpy as np
from training.revision_v22.contracts import check, digest, serial, publish
from training.revision_v22.registry import sha
from training.revision_v2.contracts import PickupV2
from .boundary import canonical_panel


@dataclass(frozen=True, slots=True)
class Rule:
    ceiling: int
    floor: float
    regret_cost: float
    min_value: float

    def __post_init__(self):
        check(
            type(self.ceiling) is int
            and self.ceiling >= 0
            and 0 < self.floor < 1
            and 0 <= self.regret_cost <= 1
            and 0 <= self.min_value <= 1,
            "Invalid probe budget",
        )


def design(menu, predictions, supported, rule):
    """Equal-weight committee. Forecast columns are actions, rows are models.

    Conditional on z=0 or 1 at action a, compare the committee expectation
    for *each* possible next action b. Sum over z before paying the cost of a.
    No sampled counterfactual is ever generated.
    """
    x = np.asarray(predictions, dtype=np.float64)
    mask = np.asarray(supported)
    check(
        type(rule) is Rule and type(menu) is tuple and canonical_panel(menu) == menu,
        "Canonical offer order required",
    )
    check(
        x.ndim == 2
        and x.shape[0] >= 2
        and x.shape[1] == len(menu)
        and np.isfinite(x).all()
        and ((0 <= x) & (x <= 1)).all()
        and mask.dtype == bool
        and mask.shape == x.shape,
        "Invalid committee",
    )
    valid = mask.all(0)
    k = int(valid.sum())
    if k < 2:
        return dict(status="INSUFFICIENT", reason="no_common_choice")
    check(k * rule.floor < 1, "Exploration floor exceeds available mass")
    q = x[:, valid]
    mu = q.mean(0)
    # joint[a,b] = sum_m p(m) P(z=1|m,a) value(m,b).
    joint = q.T @ q / len(q)
    information = joint.max(1) + (mu[None] - joint).max(1) - mu.max()
    check(information.min() >= -1e-12, "Invalid posterior expectation")
    utility = information - rule.regret_cost * (mu.max() - mu)
    request = utility.max() > max(rule.min_value, 1e-12)
    plan = np.zeros(len(menu))
    if request:
        plan[valid] = rule.floor
        plan[np.flatnonzero(valid)[utility.argmax()]] += 1 - k * rule.floor
    return dict(
        status="REQUEST" if request else "KEEP",
        support=valid.tolist(),
        information=information.clip(min=0.0).tolist(),
        utility=utility.tolist(),
        probabilities=plan.tolist(),
        eligible_indices=np.flatnonzero(valid).tolist(),
    )


def allocation_plan(monitor, head, rule, seed, menu):
    """Digest to be signed by the allocator before observing any probe outcome."""
    check(
        type(rule) is Rule
        and type(seed) is int
        and seed >= 0
        and type(menu) is tuple
        and canonical_panel(menu) == menu,
        "Unregistered sampling rule",
    )
    return digest(
        serial(
            [
                "rw226/probes/1",
                digest(__file__),
                monitor.root,
                head,
                monitor._spec()["model"],
                asdict(rule),
                seed,
                [asdict(a) for a in menu],
            ]
        )
    )


def reserve(
    monitor, head, book, slot, menu, predictions, support, rule, *, prior, seed, coverage_gap
):
    """Use a new allocated repair-fit task only. Never execute an actuator here.

    The release host supplies an authenticated monitor, pins the predeclared
    random seed and cap, and must retain the prior receipts across restarts.
    """
    from .monitor import Monitor
    from training.revision_v22.registry import Registry

    check(
        type(monitor) is Monitor
        and type(book) is Registry
        and not book.locked
        and slot in book.slots
        and sha(slot)
        and type(seed) is int
        and seed >= 0,
        "No future allocation",
    )
    state = monitor.inspect(head)
    spec = monitor._spec()
    a = book.slots[slot]
    path = monitor.path / "probes"
    check(
        type(coverage_gap) is bool
        and not path.is_symlink()
        and book.plan == allocation_plan(monitor, head, rule, seed, menu),
        "Unpinned probe plan",
    )
    ids = [val for row in book.slots.values() for val in (row.slot, row.parent, row.preparation)]
    check(
        len(ids) == len(set(ids))
        and set(ids).isdisjoint(state["spent"])
        and all(
            (r.role, r.lane, r.cycle, r.bundle) == ("repair_fit", "pickup", head, spec["model"])
            for r in book.slots.values()
        ),
        "Repeated or mixed probe evidence",
    )
    check(
        state["alarm"]
        and book.key.hex() == spec["allocator"]
        and a.role == "repair_fit"
        and a.lane == "pickup"
        and a.bundle == spec["model"]
        and a.parent not in state["spent"]
        and slot not in state["spent"]
        and slot not in book.sources
        and len(book.slots) <= rule.ceiling,
        "Only a future supported pickup after an alarm",
    )
    check(
        type(rule) is Rule and type(prior) is tuple and len(prior) < rule.ceiling,
        "Probe budget spent",
    )
    binding = digest(serial([head, book.root, asdict(rule), seed]))
    check(len(list(path.glob("*.json"))) == len(prior), "Dropped probe receipt")
    check(set(book.sources) == {r["slot"] for r in prior}, "Unsettled or uncharged probe")
    check(
        tuple(r["slot"] for r in prior) + (slot,) == tuple(book.slots)[: len(prior) + 1],
        "Out of order probe",
    )
    for i, receipt in enumerate(prior):
        check(
            receipt["binding"] == binding
            and receipt["status"] == "REQUEST"
            and receipt["number"] == i
            and receipt["slot"] != slot
            and receipt["parent"] != a.parent
            and digest(path / f"{i}.json") == digest(serial(receipt)),
            "Reused or altered charge",
        )
    info = design(menu, predictions, support, rule)
    if not coverage_gap:
        info = dict(status="KEEP", reason="sufficient_history")
    selected = None
    if info["status"] == "REQUEST":
        rng = np.random.default_rng(np.random.SeedSequence([seed, len(prior)]))
        selected = int(rng.choice(len(menu), p=info["probabilities"]))
    entry = dict(
        binding=binding,
        monitor=head,
        rule=asdict(rule),
        number=len(prior),
        slot=slot,
        parent=a.parent,
        prior_sources=book.head,
        coverage_gap=coverage_gap,
        design_input=digest(
            serial(
                [
                    np.asarray(predictions, dtype=float).tolist(),
                    np.asarray(support, dtype=bool).tolist(),
                ]
            )
        ),
        selected=selected,
        menu=[asdict(u) for u in menu],
        **info,
    )
    publish(path / f"{len(prior)}.json", entry)
    return entry


def audit():
    actions = tuple(PickupV2(x, 13) for x in (-12, 0, 12))
    supported = [[True, True, False]] * 2
    rule = Rule(2, 0.05, 0.1, 0.001)
    conflict = design(actions, [[0.98, 0.25, 1.0], [0.02, 0.65, 1.0]], supported, rule)
    same = design(actions, [[0.98, 0.25, 1.0], [0.7, 0.65, 1.0]], supported, rule)
    sparse = design(
        actions,
        [[0.98, 0.25, 1.0], [0.02, 0.65, 1.0]],
        [[True, True, False], [False, True, False]],
        rule,
    )
    check(
        (conflict["status"], same["status"], sparse["status"])
        == ("REQUEST", "KEEP", "INSUFFICIENT"),
        "Uninformative probe or unsupported request",
    )
    return dict(
        synthetic_only=True,
        requested_real_attempts=0,
        informative=conflict,
        unanimous=same,
        sparse=sparse,
    )
