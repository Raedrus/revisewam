"""Frozen GRASP entry effects on restricted pickup inputs.

The 2.2.4 model predicts short responses inside predicted event windows and
reconstructs intervening actor memory from predicted knots. Its timing kernel
retains fitted A_fit features. This is a development adapter, with no command
lookup, cyclic exchange of other candidates, calibration or dispatch authority.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from training.revision_v2 import features
from training.revision_v2.contracts import ControlV2, DEST, array, check, digest, serial
from training.revision_v21.pools import PickupPrefix
from training.revision_v22.contracts import PANEL
from training.revision_v224 import model, worker
from training.revision_v224.common import AUTH, LOCK, SEEDS
from training.revision_v225.sensors import summary

from . import boundary

LOCK_SHA = "8b3a1c55b5455688dab5b821f9d98501ca3799644a3730598cff523b53582af2"
AUTH_SHA = "300b0aa956757881299227fe5ab40592343c9dcc6d602bd6e457b50f1c10a6b1"
ARMS = ("blind", "direct", "fast", "slow", "combined", "hidden")
TILE = 6


@dataclass(frozen=True, slots=True)
class Effects:
    indices: tuple
    goals: torch.Tensor
    key: torch.Tensor
    predictions: tuple
    observation: str

    def prefix(self, seed_index, mode="main"):
        """Same 64-D ordering as the inherited A-side model, at arbitrary N."""
        check(type(seed_index) is int and 0 <= seed_index < len(SEEDS) and self.indices,
              "No admitted prediction or invalid member")
        check(mode in ("main", "combined", "slow", "fast", "blind", "direct", "hidden"),
              "Invalid or cross-candidate effect")
        prediction = self.predictions[seed_index]
        if mode == "hidden":
            prediction = dict(prediction, arms={**prediction["arms"],
                                                 "combined": prediction["arms"]["hidden"]})
            mode = "main"
        effect = summary(prediction, mode)
        n = len(self.indices)
        end = torch.cat((effect[:, 6:8], effect[:, :6], effect[:, 8:]), dim=1)
        return PickupPrefix(self.key[None].expand(n, -1).clone(), self.goals.clone(),
                            effect.new_tensor(DEST).expand(n, -1).clone(),
                            effect[:, :4].clone(), effect, end)


def _request(pickup, panel, admitted):
    check(type(pickup) is boundary.Pickup, "Only restricted pickup evidence is accepted")
    array(pickup.views, (2, 128, 128, 3), np.uint8)
    array(pickup.history, (5, 9))
    array(pickup.previous, (9,))
    array(pickup.pixels, (7,))
    panel = tuple(panel)
    boundary.canonical_panel(panel)  # validates uniqueness and public physical range
    mask = (True,)*len(panel) if admitted is None else tuple(admitted)
    check(len(mask) == len(panel) and all(type(v) is bool for v in mask), "Invalid action mask")
    indices = tuple(i for i, allowed in enumerate(mask) if allowed)
    wire = b"".join(pickup.goal(panel[i]) for i in indices)
    goals = np.frombuffer(wire, "<f4").reshape(-1, 6).copy()
    check(len({g.tobytes() for g in goals}) == len(indices) and np.isfinite(goals).all(),
          "Distinct admissible intents alias at decoder precision")
    return indices, goals


def _tile(state, actor, fk, fast, fitted):
    """Use the exact v224 recurrence and outcome transform without its fixed menu."""
    arms, _, events, ticks, slow = model.features(state, actor, fk, fast, fitted)
    values = {}
    for name in ARMS:
        y = model.apply(fitted["heads"][name], arms[name])
        mass = y[:, 8:].clamp_min(0)
        total = mass.sum(1, keepdim=True)
        mass = torch.where(total > 0, mass/total.clamp_min(1.e-8), torch.full_like(mass, .25))
        result = torch.cat((model.decode(y[:, :6]), y[:, 6:7], y[:, 7:8].clamp(0, 1), mass), 1)
        check(result.shape == (len(state.q), 12) and torch.isfinite(result).all(),
              "Invalid predicted response")
        values[name] = result.tolist()
    return dict(arms=values, events=events.tolist(), ticks=ticks, state=slow.tolist())


def _blocks(arguments):
    """Preserve numerical row positions, independently of competition or masking.

    The legacy CPU matrix kernel treats partial tail rows differently. Its
    historical anchors retain their original floating-point lanes *only* for
    arithmetic parity. New real-valued proposals use uniform six-row blocks.
    Missing lanes repeat an admitted row and never reach the returned output.
    No action value, eligibility, learned parameter or goal comes from a lane.
    """
    slots = {a: i for i, a in enumerate(PANEL)}
    old = [(slots[a], i) for i, a in enumerate(arguments) if a in slots]
    if old:
        rows = [old[0][1]] * len(slots)
        for lane, i in old:
            rows[lane] = i
        yield rows, old
    fresh = sorted((i for i, a in enumerate(arguments) if a not in slots),
                   key=lambda i: (arguments[i].x, arguments[i].z))
    for start in range(0, len(fresh), TILE):
        real = fresh[start:start+TILE]
        yield real + [real[-1]]*(TILE-len(real)), list(enumerate(real))


def _forecast(state, actor, fk, fast, fitted, blocks):
    n = len(state.q)
    out = dict(arms={k: [None]*n for k in ARMS}, events=[None]*n, ticks=[None]*n, state=[None]*n)
    for rows, real in blocks:
        result = _tile(model.subset(state, torch.tensor(rows)), actor, fk, fast, fitted)
        for lane, i in real:
            for name in ARMS:
                out["arms"][name][i] = result["arms"][name][lane]
            for name in ("events", "ticks", "state"):
                out[name][i] = result[name][lane]
    return out


class Predictor:
    """Load only through the frozen authority. No invocation bank or episode reader."""

    def __init__(self):
        check(digest(LOCK) == LOCK_SHA and digest(AUTH) == AUTH_SHA, "Changed forecast provenance")
        service = worker.Service()  # verifies exact weights, sources, actor and fast model fingerprints
        self.net, self.fk = service.net, service.fk
        self.actor, self.vision = service.actors[0], service.vision[0]
        self.fits = []
        for seed in SEEDS:
            fast, fitted = service.fits[0, seed]
            use = {k: fitted[k] for k in ("timing", "state", "gap")}
            use["heads"] = {name: fitted["heads"][name] for name in ARMS}
            self.fits.append((fast, use))
        self.identity = digest(serial([LOCK_SHA, AUTH_SHA, features.DINO_SHA,
                                       digest(Path(boundary.__file__)), digest(Path(__file__))]))

    @torch.inference_mode()
    def predict(self, pickup, panel=PANEL, admitted=None):
        """Fresh reset only. Returns admitted rows in caller order. No fallback action."""
        panel = tuple(panel)
        indices, goals = _request(pickup, panel, admitted)
        observation = digest(b"".join(a.tobytes() for a in
                             (pickup.views, pickup.history, pickup.previous, pickup.pixels, goals)))
        if not indices:
            return Effects((), torch.from_numpy(goals), torch.empty(0), (), observation)
        p = ControlV2(pickup.history, pickup.previous, pickup.views[1], pickup.views[0],
                      0, 0, 0, goals[0])
        views = pickup.views.copy()
        patch = features.patches(self.net, views)
        key = patch.flatten().cpu()
        desc = patch.mean((-1, -2)).reshape(1, 768)
        compact = torch.from_numpy(features.compact(views[None])).to(desc.device)
        visual = self.vision.encode_vision(desc, compact).cpu()
        state = worker.entry(self.actor, p, pickup.pixels, goals, visual)
        blocks = tuple(_blocks(tuple(panel[i] for i in indices)))
        preds = tuple(_forecast(state, self.actor, self.fk, *fit, blocks) for fit in self.fits)
        return Effects(indices, torch.from_numpy(goals), key, preds, observation)
