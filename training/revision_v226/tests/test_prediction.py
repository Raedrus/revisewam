"""Variable effect menu and input-boundary checks without a GPU or data files."""
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from training.revision_v2.contracts import PickupV2
from training.revision_v21.pools import PickupPrefix
from training.revision_v22.contracts import PANEL
from training.revision_v225 import models
from training.revision_v226 import prediction as pred
from training.revision_v226.boundary import Pickup
from training.revision_v226.effect_probe import INTERIOR


@pytest.fixture
def pickup():
    return Pickup((.45, -.1, .008), (1., 0.), np.zeros((2, 128, 128, 3), np.uint8),
                  np.zeros(7, np.float32), np.zeros((5, 9), np.float32), np.zeros(9, np.float32))


def test_only_restricted_inputs(pickup):
    for bad in (dict(pickup=pickup, grade=1), SimpleNamespace(pickup=pickup, future=None),
                replace(pickup, views=np.zeros((2, 960, 1280, 3), np.uint8)),
                replace(pickup, history=np.zeros((6, 9), np.float32))):
        with pytest.raises(ValueError):
            pred._request(bad, PANEL, None)
    for mask in ((True,), (1,)*7, (True,)*8):
        with pytest.raises(ValueError):
            pred._request(pickup, PANEL, mask)
    with pytest.raises(ValueError):
        pred._request(pickup, PANEL+(PANEL[0],), None)


def test_mask_before_encoding_and_no_fallback(pickup):
    panel = PANEL + INTERIOR
    pos = 10
    indices, goals = pred._request(pickup, panel, tuple(i == pos for i in range(16)))
    assert indices == (pos,) and goals.tobytes() == pickup.goal(panel[pos])
    assert goals.tobytes() not in {pickup.goal(a) for a in PANEL}
    empty = pred.Predictor.__new__(pred.Predictor).predict(pickup, panel, (False,)*16)
    assert empty.indices == () and empty.predictions == () and empty.goals.shape == (0, 6)
    with pytest.raises(ValueError):
        empty.prefix(0)


@pytest.mark.parametrize("panel", [PANEL, INTERIOR[:1], INTERIOR, PANEL+INTERIOR, (PANEL[-1],)])
def test_no_padded_actions_escape(panel):
    for args in (panel, panel[::-1]):
        indices = []
        for rows, live in pred._blocks(args):
            assert all(0 <= i < len(args) for i in rows)
            for lane, idx in live:
                assert rows[lane] == idx
                if args[idx] in PANEL:
                    assert lane == PANEL.index(args[idx])
                indices.append(idx)
        assert sorted(indices) == list(range(len(panel)))


def test_prefix_matches_legacy_schema_no_lookup_or_swaps():
    n = len(PANEL)
    goals = torch.arange(n*6).reshape(n, 6).float()
    key = torch.arange(12288).float()
    response = dict(arms={name: [[.1]*12]*n for name in pred.ARMS}, state=[[.2]*26]*n,
                    events=[[4, 16]]*n, ticks=[18]*n)
    batch = pred.Effects(tuple(range(n)), goals, key, (response,)*3, "detached")
    old = models.prefix(dict(key=key, intent=goals, predictions=[response], input=""), 0)
    for mode in ("main", "combined", "fast", "slow", "hidden", "direct", "blind"):
        now = batch.prefix(0, mode)
        assert type(now) is PickupPrefix
        assert all(torch.equal(getattr(old, f.name), getattr(now, f.name)) for f in fields(old))
    for mode in ("command", "shuffled", "raw"):
        with pytest.raises(ValueError):
            batch.prefix(0, mode)
    with pytest.raises(ValueError):
        batch.prefix(-1)
