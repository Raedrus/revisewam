"""Entry support and finite choices. No registry, environment or evaluation imports."""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from training.revision_v2.contracts import PickupV2, check
from .contracts import PANEL


@dataclass(frozen=True, slots=True)
class Option:
    skill: str
    intent: PickupV2 | None = None
    resume: bool = False

    def __post_init__(self):
        check(self.skill in ("GRASP", "CARRY", "PLACE") and
              ((self.skill == "GRASP" and type(self.intent) is PickupV2) or
               (self.skill != "GRASP" and self.intent is None)) and
              type(self.resume) is bool, "Option schema")


def choose(options, forecasts, rejected, *, terminal=False):
    """Immutable order breaks exact ties. Guards never provide replacement values."""
    check(options and len(options) == len(set(options)) == len(forecasts) == len(rejected),
          "Incomplete decision")
    usable = []
    for k, (f, reason) in enumerate(zip(forecasts, rejected, strict=True)):
        if reason is None:
            check(f is not None and np.isfinite(f) and 0 <= f <= 1, "Missing task value")
            if f > 0:
                usable.append(k)
        else:
            check(isinstance(reason, str) and reason and f is None, "Ambiguous veto")
    if terminal or not usable:
        return None, "STOP" if terminal else "ABSTAIN"
    selected = max(usable, key=forecasts.__getitem__)
    return selected, options[selected].skill


def matrix(features, actions, mean, rms):
    """One continuous visual-action interaction with a finite per-command intercept."""
    x = (features - mean) / rms
    n = len(x)
    check(x.shape == (n, 768) and len(actions) == n and np.isfinite(x).all(), "Feature shape")
    u = np.stack([a.normalized() for a in actions]).astype(np.float64)
    hot = np.eye(len(PANEL))[[PANEL.index(a) for a in actions]]
    return np.column_stack([np.ones(n), u, hot, x, x*u[:, :1], x*u[:, 1:]])


def lift_scores(model, feature):
    check(type(feature) is np.ndarray and feature.shape == (768,), "Single exposure")
    rows = matrix(np.broadcast_to(feature, (len(PANEL), 768)), PANEL, model["mean"], model["rms"])
    return expit(rows @ model["weights"])


def observation_decision(model, feature, *, localized, free_hand):
    """One-step commissioning. No support claim for unqualified downstream skills."""
    options = tuple(Option("GRASP", a) for a in PANEL) + (Option("CARRY"), Option("PLACE"))
    reasons = [None if localized and free_hand else "no_free_pickup_evidence"] * len(PANEL)
    reasons += ["unqualified_carry_entry", "unqualified_place_entry"]
    scores = lift_scores(model, feature).tolist() if reasons[0] is None else [None]*len(PANEL)
    scores += [None, None]
    pick, result = choose(options, scores, reasons)
    return dict(panel=[[a.x, a.z] for a in PANEL], options=[o.skill for o in options],
                rejected=reasons, scores=scores, pick=pick, result=result,
                intent=None if pick is None else [PANEL[pick].x, PANEL[pick].z])
