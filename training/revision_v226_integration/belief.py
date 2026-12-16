"""Sensor-side JEPA. Future observations are arguments to the loss only.

The recurrent state is explicit. Imagining any number of actions never advances
the live state. A blind arm loses the argument, the skill and all descendants
of the current command before any predictor layer, including the macro summary.
"""

from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v2.contracts import check
from training.revision_v223.visual import supply, sliced
from .fixture import valid

PENALTIES = ("plain", "sliced", "supply", "both")


@dataclass(frozen=True, slots=True)
class Stream:
    sensors: torch.Tensor
    station: torch.Tensor

    def __post_init__(self):
        n, t = self.sensors.shape[:2]
        check(
            n > 0
            and t > 0
            and valid(self.sensors, (n, t, 160))
            and valid(self.station, (n, t, 32))
            and not self.sensors.requires_grad
            and not self.station.requires_grad,
            "Expect detached task sensor embeddings and station slots",
        )

    def select(self, ix):
        return Stream(self.sensors[:, ix], self.station[:, ix])


@dataclass(frozen=True, slots=True)
class Action:
    description: torch.Tensor
    effects: torch.Tensor

    def __post_init__(self):
        n, k = self.description.shape[:2]
        check(
            k > 0
            and n > 0
            and valid(self.description, (n, k, 10))
            and valid(self.effects, (n, k, 64))
            and not self.description.requires_grad
            and not self.effects.requires_grad,
            "Bad or non-detached causal option",
        )


@dataclass(frozen=True, slots=True)
class State:
    intermediate: torch.Tensor
    dynamic: torch.Tensor
    hidden: torch.Tensor
    context: torch.Tensor

    @property
    def last(self):
        return self.dynamic[:, -1]


@dataclass(frozen=True, slots=True)
class Forecast:
    successor: torch.Tensor
    branch: torch.Tensor
    duration: torch.Tensor
    eligibility: torch.Tensor
    remaining: torch.Tensor


class Belief(nn.Module):
    """No index, task label, elapsed stage or measured time-to-go."""

    def __init__(self, *, blind=False):
        super().__init__()
        check(type(blind) is bool, "Unregistered predictor")
        self.register_buffer("hidden_action", torch.tensor(blind))
        self.encoder = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), nn.LayerNorm(96))
        self.recurrent = nn.GRU(96, 64, batch_first=True)
        self.norm = nn.LayerNorm(64)
        self.static = nn.Sequential(nn.Linear(32, 32), nn.LayerNorm(32))
        self.world = nn.Sequential(
            nn.Linear(64 + 32 + 74, 128), nn.SiLU(), nn.Linear(128, 64 + 3 + 1 + 1)
        )
        self.leaf = nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 1))
        g = torch.Generator().manual_seed(22601)
        axes = (
            torch.linalg.qr(torch.randn(8, 64, 8, generator=g)).Q.transpose(-1, -2).reshape(64, 64)
        )
        self.register_buffer("axes", axes)

    def observe(self, x, hidden=None):
        check(
            type(x) is Stream and (hidden is None or valid(hidden, (1, len(x.sensors), 64))),
            "Missing or substituted belief state",
        )
        if not self.training and x.sensors.size(1) > 1:
            steps = []
            for i in range(x.sensors.size(1)):
                s = self.observe(x.select(slice(i, i + 1)), hidden)
                steps.append(s)
                hidden = s.hidden
            return State(
                torch.cat([s.intermediate for s in steps], 1),
                torch.cat([s.dynamic for s in steps], 1),
                hidden,
                torch.cat([s.context for s in steps], 1),
            )
        h = self.encoder(x.sensors)
        z, m = self.recurrent(h, hidden)
        return State(h, self.norm(z), m, self.static(x.station))

    def predict(self, state, station, action):
        check(type(action) is Action, "Missing action")
        n, k = action.description.shape[:2]
        check(valid(state, (n, 64)) and valid(station, (n, 32)), "Invalid predictor input")
        # A seven-row matrix changes numerical kernels between leading and tail
        # rows on this CPU. Score every candidate in the same single-action lane.
        # The state batch is independent of menu width and remains vectorized.
        if k > 1:
            parts = [
                self.predict(
                    state,
                    station,
                    Action(
                        action.description[:, i : i + 1].clone(),
                        action.effects[:, i : i + 1].clone(),
                    ),
                )
                for i in range(k)
            ]
            return Forecast(
                *(
                    torch.cat([getattr(p, key) for p in parts], dim=1)
                    for key in Forecast.__dataclass_fields__
                )
            )
        a = torch.cat([action.description, action.effects], -1)
        if bool(self.hidden_action):
            a = torch.zeros_like(a)
        ctx = station[:, None].expand(n, k, 32)
        z = state[:, None].expand(n, k, 64)
        y = self.world(torch.cat((z, ctx, a), -1))
        dz, logits, ticks, support = y.split((64, 3, 1, 1), -1)
        future = z + dz
        value = self.leaf(torch.cat((future, ctx), -1)).squeeze(-1)
        return Forecast(
            future, logits, 1.0 + F.softplus(ticks.squeeze(-1)), support.squeeze(-1), value
        )

    def penalty(self, state, variant):
        check(
            variant in PENALTIES and state.dynamic.shape[1:] == (4, 64),
            "Penalty must use exactly four factual prefixes",
        )
        h, z = state.intermediate, state.dynamic
        result = z.new_zeros(())
        if variant in ("sliced", "both"):
            result = result + sliced(z, self.axes)
        if variant in ("supply", "both"):
            result = result + supply(h.flatten(0, 1), z.flatten(0, 1))
        return result


def balanced(loss, owner, valid_rows):
    check(
        loss.ndim == 1
        and valid_rows.dtype == torch.bool
        and owner.dtype == torch.long
        and loss.shape == owner.shape == valid_rows.shape
        and valid_rows.any()
        and torch.isfinite(loss[valid_rows]).all(),
        "Invalid or empty target mask",
    )
    group = owner[valid_rows]
    values = loss[valid_rows]
    _, idx, count = group.unique(return_inverse=True, return_counts=True)
    return (values / count[idx]).sum() / len(count)


def objective(
    model,
    past,
    executed,
    later,
    owner,
    aligned,
    *,
    penalty,
    coefficient,
    branches=None,
    duration=None,
    eligible=None,
    continuation=None
):
    """One executed alternative only. Never compute a target from a sibling offer.

    The caller establishes causal alignment through the last verified factual
    write. Ineligible records remain charged but cannot enter regularization.
    """
    n = len(past.sensors)
    check(
        type(model) is Belief
        and type(past) is Stream
        and type(later) is Stream
        and later.sensors.shape[:2] == (n, 1)
        and type(executed) is Action
        and executed.effects.shape[:2] == (n, 1)
        and owner.shape == aligned.shape == (n,)
        and aligned.dtype == torch.bool
        and aligned.any()
        and 0 <= coefficient <= 1,
        "Expected one factual transition per row",
    )
    state = model.observe(past)
    out = model.predict(state.last, state.context[:, -1], executed)
    with torch.no_grad():
        target = model.observe(later, state.hidden.detach()).last
    loss = balanced(
        F.smooth_l1_loss(out.successor[:, 0], target, reduction="none").mean(1), owner, aligned
    )
    # Regularize one complete prefix per physical parent so extra siblings cannot upweight it.
    mask = torch.zeros_like(aligned)
    for p in owner[aligned].unique():
        mask[torch.where(aligned & (owner == p))[0][0]] = True
    sub = State(
        state.intermediate[mask], state.dynamic[mask], state.hidden[:, mask], state.context[mask]
    )
    reg = model.penalty(sub, penalty)
    terms = {"next": loss, "regularizer": reg * coefficient}
    if branches is not None:
        check(
            branches.shape == (n,)
            and branches.dtype == torch.long
            and ((branches >= -1) & (branches < 3)).all(),
            "Undeclared mutually exclusive branch",
        )
        ok = aligned & (branches >= 0)
        if ok.any():
            ce = F.cross_entropy(out.branch[:, 0], branches.clamp_min(0), reduction="none")
            terms["branch"] = balanced(ce, owner, ok)
    for name, y, pred in (
        ("duration", duration, out.duration),
        ("eligible", eligible, out.eligibility),
        ("continuation", continuation, out.remaining),
    ):
        if y is None:
            continue
        check(
            y.shape == (n,)
            and y.is_floating_point()
            and not y.requires_grad
            and not y.isinf().any(),
            "Invalid factual measurement",
        )
        ok = aligned & y.isfinite()
        if name == "continuation":
            check(
                branches is not None and not (ok & (branches != 2)).any(),
                "Terminal outcome used in continuation",
            )
        if not ok.any():
            continue
        if name == "duration":
            check((y[ok] >= 1).all(), "Negative duration")
            l = F.smooth_l1_loss(pred[:, 0], y.nan_to_num(), reduction="none")
        else:
            check(((y[ok] >= 0) & (y[ok] <= 1)).all(), "Invalid probability")
            l = F.binary_cross_entropy_with_logits(pred[:, 0], y.nan_to_num(), reduction="none")
        terms[name] = balanced(l, owner, ok)
    return terms
