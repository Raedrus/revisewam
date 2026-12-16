"""Counterfactual bounds for a fixed two-transition backup, with no trial access."""

import torch
from training.revision_v22.contracts import check
from training.revision_v22.revision import probability
from training.revision_v226.dispatch import choose


def extremes(conditional, valid):
    """Endpoints of the assigned atom simplex, before the nonlinear option backup.

    Requires the same terminal atom law at each occurrence of a root action.
    The max of nondecreasing child payoffs is nondecreasing. If any terminal
    reads a different law, fixed-action bounds must be recomputed separately.
    """
    probability(conditional)
    check(
        conditional.ndim == 3
        and conditional.shape[:2] == valid.shape
        and valid.dtype == torch.bool
        and valid.any(-1).all()
        and not conditional.requires_grad,
        "Unsupported conditional law",
    )
    payoff = conditional.double().prod(-1)

    def one(i):
        return torch.nn.functional.one_hot(i, valid.shape[1]).to(conditional.dtype)

    return one(payoff.masked_fill(~valid, torch.inf).argmin(1)), one(
        payoff.masked_fill(~valid, -torch.inf).argmax(1)
    )


def leverage(options, low, high, original, observed):
    """Necessary leverage condition only. A learned update need not reach either endpoint."""
    check(
        type(options) is tuple
        and len(options) >= 2
        and len(options) == len(low) == len(high) == len(original) == len(observed),
        "Incomparable menus",
    )
    legal = [i for i, x in enumerate(low) if x is not None]
    for i, values in enumerate(zip(low, high, original, observed, strict=True)):
        if i not in legal:
            check(all(x is None for x in values), "Different option support")
            continue
        a, b, c, d = values
        check(
            all(type(x) is float and 0 <= x <= 1 for x in values)
            and a <= b
            and a - 1.0e-12 <= min(c, d) <= max(c, d) <= b + 1.0e-12,
            "Outside fixed-tree range",
        )
    veto = [None if i in legal else "unsupported" for i in range(len(low))]
    pick = lambda scores: choose(options, scores, veto)[0]
    before, after = pick(original), pick(observed)
    row = dict(
        legal=len(legal),
        low=low,
        high=high,
        original=before,
        revised=after,
        switched=before != after,
        feasible=None,
        gap=None,
    )
    if before is None or len(legal) < 2:
        return row
    best = [low[i] if i == before else high[i] for i in range(len(options))]
    gap = low[before] - max(high[i] for i in legal if i != before)
    feasible = pick(best) != before
    check(feasible or before == after, "Certified impossible switch")
    return dict(row, feasible=feasible, gap=gap)


def verdict(old_detail, access, tree):
    """Withhold discovery on a recovered target or an untested execution.
    This audit is separate from the real admission mechanism.
    """
    required = {"scene", "old_detail", "restricted", "shuffled"}
    check(
        set(access) == required and old_detail["eligible"] == access["scene"]["evaluated"],
        "Missing access control",
    )
    reasons = []
    if old_detail["eligible"] == 0:
        reasons.append("missing_measured_access")
    elif old_detail["eligible"] == old_detail["matching_labels"] and old_detail["same_gain"]:
        reasons.append("old_detail_sufficient")
    if not tree["multiple"]:
        reasons.append("no_competition")
    elif not tree["possible"]:
        reasons.append("inaccessible_margin")
    elif not tree["changed_by_refinement"]:
        reasons.append("no_changed_choice")
    if not tree["independent_outcomes"]:
        reasons.append("no_execution_test")
    return dict(holds=reasons, eligible_for_review=not reasons, discovery_claim=False)
