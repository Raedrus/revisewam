"""Pure within-packet comparisons of two already-admitted historical options.

Only the frozen continuation, transition distribution, skill preference and
conditional payoff cross this boundary. The recorded choice is checked outside.
"""
from dataclasses import dataclass
import numpy as np
from training.revision_v2.contracts import check

SKILLS = ("CARRY", "PLACE")


def probabilities(data, shape):
    x = np.asarray(data, dtype=np.float64)
    check(x.shape == shape and np.isfinite(x).all() and (x >= 0).all() and (x <= 1).all(),
          "Invalid route forecast")
    return x


@dataclass(frozen=True, slots=True)
class Competition:
    # [member, option, branch] in failure, terminal and successor order.
    branch: tuple
    leaf: tuple
    payoff: tuple
    preference: tuple

    def arrays(self):
        branch = probabilities(self.branch, (3, 2, 3))
        check(np.allclose(branch.sum(-1), 1., atol=1e-6, rtol=0), "Unnormalized route branch")
        return (branch, *(probabilities(x, (3, 2)) for x in
                          (self.leaf, self.payoff, self.preference)))


def backup(branch, leaf, payoff):
    return branch[:, :, 1]*payoff + branch[:, :, 2]*leaf


def compare(packet):
    """Hold the admitted pair and every unmodified factor fixed, member by member.

    Sharing a factor uses the same two options' arithmetic mean, without any
    other attempt or later tick. Removing the successor term leaves failure
    and transition mass untouched. Availability controls see no model outputs.
    """
    check(type(packet) is Competition, "Only a causal route packet is allowed")
    b, leaf, pay, pref = packet.arrays()
    shared_leaf = leaf.mean(axis=1, keepdims=True)
    shared_branch = b.mean(axis=1, keepdims=True)
    value = backup(b, leaf, pay)
    scores = dict(full=pref*value, shared_leaf=pref*backup(b, shared_leaf, pay),
                  shared_branch=pref*backup(shared_branch, leaf, pay),
                  shared_both=pref*backup(shared_branch, shared_leaf, pay),
                  terminal_only=pref*backup(b, 0., pay),
                  no_preference=value, preference_only=pref)
    means = {k: v.mean(axis=0).tolist() for k, v in scores.items()}
    # Fixed historical tie order. A zero maximum never emits a command.
    choices = {name: SKILLS[int(np.argmax(row))] if max(row) > 0 else "ABSTAIN"
               for name, row in means.items()}
    choices.update(continue_until_finish="CARRY", switch_when_available="PLACE")
    return dict(scores=means, choices=choices, values=value.tolist())


def from_forecasts(carry, place, route):
    """CARRY payoff persists from its invocation, PLACE uses this entry only."""
    check(len(carry) == len(place) == len(route) == 3, "Missing route member")
    opening = probabilities([[x["opening"], x["withdrawal"]] for x in place], (3, 2))
    pay = tuple(zip(carry, opening.prod(axis=1).tolist(), strict=True))
    return Competition(tuple(r["branch"][7:9] for r in route),
                       tuple(r["continuation"][7:9] for r in route), pay,
                       tuple(r["preference"][1:3] for r in route))
