"""Audit-only frozen effects on one pre-existing initial sensor packet.

The original seven-way worker is used as an independent arithmetic reference
on the very same restricted crops. Neither the original unrestricted image
path nor execution of an interior action is being qualified.
"""
from dataclasses import fields, replace
import json

import numpy as np
import torch

from training.revision_v2.contracts import ControlV2, PickupV2, check, digest, serial
from training.revision_v224 import worker
from training.revision_v224.common import PANEL, SEEDS
from training.revision_v225 import models
from . import boundary
from .control_replay import observations
from .prediction import ARMS, LOCK_SHA, TILE, Predictor

# A synthetic serialization and inference fixture, deliberately not a registration.
INTERIOR = tuple(PickupV2(-10.25 + 4.75*i, 13.125 + .375*i) for i in range(9))


def _rows(batch):
    """One comparable digest per action, including all seeds and event times."""
    return tuple(digest(serial([dict(arms={k: row["arms"][k][i] for k in ARMS},
                                     events=row["events"][i], ticks=row["ticks"][i],
                                     state=row["state"][i]) for row in batch.predictions]))
                 for i in range(len(batch.indices)))


def _reference(pickup, batch):
    goals = np.stack([np.frombuffer(pickup.goal(a), "<f4") for a in PANEL])
    p = ControlV2(pickup.history, pickup.previous, pickup.views[1], pickup.views[0],
                  0, 0, 0, goals[0])
    service = worker.Service()
    original = service.read(worker.encode(p, pickup.pixels, goals))
    # The A-side key also originates at the restricted boundary.
    key = worker.features.patches(service.net, pickup.views.copy()).flatten().cpu()
    menu = dict(key=key, intent=torch.from_numpy(goals),
                predictions=[original["seeds"][str(seed)] for seed in SEEDS],
                input=original["observation"])
    for i, old in enumerate(menu["predictions"]):
        expected = dict(old, arms={k: old["arms"][k] for k in ARMS})
        check(serial(batch.predictions[i]) == serial(expected), "Frozen response parity")
        a, b = batch.prefix(i), models.prefix(menu, i)
        check(all(torch.equal(getattr(a, f.name), getattr(b, f.name)) for f in fields(a)),
              "Restricted prefix parity")


@torch.inference_mode()
def audit():
    o = next(observations())
    pickup = boundary.localize(o)
    engine = Predictor()
    fixed = engine.predict(pickup)
    _reference(pickup, fixed)
    anchor_rows = _rows(fixed)
    full = PANEL + INTERIOR
    menu = engine.predict(pickup, full)
    rows = _rows(menu)
    check(rows[:len(PANEL)] == anchor_rows, "Interior rows changed anchor predictions")
    reverse = engine.predict(pickup, full[::-1])
    check(rows[::-1] == _rows(reverse) and torch.equal(menu.goals.flip(0), reverse.goals),
          "Permutation-dependent prediction")
    # Only one real-valued proposal is admitted in this software test.
    i = len(PANEL) + 4
    single = engine.predict(pickup, (full[i],))
    only = engine.predict(pickup, full, tuple(j == i for j in range(len(full))))
    check(only.indices == (i,) and only.observation == single.observation and
          _rows(single) == _rows(only) == (rows[i],) and
          only.goals.numpy().tobytes() == pickup.goal(full[i]), "Masked sibling leakage")
    patch = replace(o, workspace=o.workspace.copy())
    patch.workspace[324:424, 821:921] = (255, 128, 0)
    shifted = engine.predict(boundary.localize(patch))
    check(shifted.observation == fixed.observation and _rows(shifted) == anchor_rows
          and torch.equal(shifted.key, fixed.key), "Station leakage into pickup forecasts")
    ticks = [t for result in menu.predictions for t in result["ticks"]]
    return dict(scope="One archived initial exposure, restricted crops, offline GRASP predictions only",
                sensor=o.key(), model=engine.identity, inherited_lock=LOCK_SHA, seeds=list(SEEDS),
                inherited_timing="Frozen nonparametric timing kernel with A_fit reference features",
                timing="No live deadline assessed", max_predicted_micro_steps=max(ticks),
                arms=list(ARMS), anchor_parity=len(PANEL), prefix_parity_per_seed=True,
                station_invariance=True, permutation_parity=True, mask_parity=True,
                single_candidate_parity=True, interior_tile_width=TILE, proposals=len(full),
                interior_predictions=len(INTERIOR), sample_mm=[full[i].x, full[i].z],
                sample_goal=pickup.goal(full[i]).hex(), sample_response=rows[i],
                responses=list(rows), calibrated_interior=False, dispatches=0)


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True))
