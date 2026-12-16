"""Factor stable station-slot addresses from current RGB and patch content.

No physical labels or geometry metadata are accepted. A 'slot' is an ordered
learned region. A persistent key alone cannot certify what it identifies.
"""

from copy import deepcopy
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F

from training.revision_v2.contracts import check
from training.revision_v21.relabel import fingerprint
from training.world_model.models_v21 import FixtureEncoderV21, RelationalScorerV21, Place21


def valid(t, shape):
    return (
        type(t) is torch.Tensor
        and t.shape == shape
        and t.dtype == torch.float32
        and bool(torch.isfinite(t).all())
    )


@dataclass(frozen=True, slots=True)
class Slots:
    address: torch.Tensor
    content: torch.Tensor
    pooled: torch.Tensor

    def __post_init__(self):
        n = len(self.address)
        check(
            n
            and valid(self.address, (n, 4, 32))
            and valid(self.content, (n, 4, 32))
            and valid(self.pooled, (n, 32)),
            "Unusable station evidence",
        )

    def read(self, first=None, *, mode="locked"):
        check(mode in ("locked", "content", "refreshed"), "Unregistered address mode")
        if first is not None:
            check(
                type(first) is Slots and first.address.shape == self.address.shape,
                "Incompatible binding",
            )
        key = self.content if mode == "content" else self.address
        if first is not None and mode == "locked":
            key = first.address
        return torch.cat((key, self.content), -1), self.pooled


class Station(FixtureEncoderV21):
    """Share the inherited raw feature path. No global path around the slots."""

    def observe(self, local, context):
        n = len(local)
        check(
            valid(local, (n, 3, 128, 192))
            and valid(context, (n, 16, 24, 384))
            and n
            and not local.requires_grad
            and not context.requires_grad,
            "Detached fixture packet",
        )

        def grid(x):
            return x.expand(n, -1, -1, -1).permute(0, 2, 3, 1)

        frame = self.local(torch.cat((local, self.plane.expand(n, -1, -1, -1)), 1))
        low = F.avg_pool2d(frame, 2).permute(0, 2, 3, 1)
        coarse = self.fuse(
            torch.cat((low, self.project(context), grid(self.context_xy)), -1)
        ).flatten(1, 2)
        detail = self.fine(torch.cat((frame.permute(0, 2, 3, 1), grid(self.local_xy)), -1)).flatten(
            1, 2
        )
        q = (self.queries + self.coord(self.anchors.tanh()))[None].expand(n, -1, -1)
        wide = self.coarse(q, coarse, coarse, need_weights=False)[0]
        fine = self.refine(q + wide, detail, detail, need_weights=False)[0]
        # The hand-to-fixture key never contains the next exposure's content.
        # Identity formation is deliberately separately testable at the first view.
        return Slots(self.slot(q + wide), self.slot(wide + fine), self.pool((wide + fine).mean(1)))

    def forward(self, local, context):
        return self.observe(local, context).read()


class AddressScore(RelationalScorerV21):
    """One hand query, distinct key and value projections, no action or prior decision."""

    def forward(self, c, v, f_place):
        n = len(c)
        packed, g = v
        check(
            self.interaction == "slots"
            and valid(c, (n, 4))
            and valid(packed, (n, 4, 64))
            and valid(g, (n, 32))
            and valid(f_place, (n, 64)),
            "Invalid or legacy unbound slot input",
        )
        keys, values = packed.split(32, dim=-1)
        attn = self.cross(self.q(c)[:, None], keys, values, need_weights=False)[0].squeeze(1)
        product = self.hold(c) * self.fixture(g) / math.sqrt(32)
        parts = [norm(x) for norm, x in zip(self.norm, (c, g, attn, product, f_place), strict=True)]
        return self.output(torch.cat(parts, 1))


def convert(place):
    """Copy only compatible trained tensors. Preserve the source and old four coordinates."""
    check(
        type(place) is Place21
        and type(place.fixture) is FixtureEncoderV21
        and type(place.score) is RelationalScorerV21
        and place.score.interaction == "slots"
        and place.rectangular
        and not place.training
        and not any(p.requires_grad for p in place.parameters()),
        "Require immutable original Place21",
    )
    result = deepcopy(place)
    # All parameters and buffers are overwritten. Do not advance the caller's RNG.
    with torch.random.fork_rng(devices=[]):
        result.fixture = Station()
        result.score = AddressScore()
    for new, old in ((result.fixture, place.fixture), (result.score, place.score)):
        new.load_state_dict(old.state_dict(), strict=True)
    # The changed computation must have a different fingerprint even before fitting.
    result.fixture.register_buffer("i01_address_schema", torch.tensor([1], dtype=torch.uint8))
    result.score.register_buffer("i01_read_schema", torch.tensor([1], dtype=torch.uint8))
    check(
        fingerprint(result.reader) == fingerprint(place.reader)
        and fingerprint(result) != fingerprint(place),
        "Unversioned transfer",
    )
    return result.eval().requires_grad_(False)


class Track:
    """One immutable model and one continuous sensor stream. Reset by constructing a new track."""

    def __init__(self, station):
        check(
            type(station) is Station
            and not station.training
            and not any(p.requires_grad for p in station.parameters()),
            "Unfrozen station",
        )
        self._net = station
        self._seal = fingerprint(station)
        self._first = None
        self._last = -1

    @torch.inference_mode()
    def observe(self, exposure, local, context):
        check(
            type(exposure) is int
            and exposure > self._last
            and (self._last >= 0 or exposure == 0)
            and len(local) == 1
            and self._seal == fingerprint(self._net)
            and not self._net.training,
            "Stale exposure, cold-start error or changed model",
        )
        frame = self._net.observe(local, context)
        if self._first is None:
            self._first = Slots(*(z.clone() for z in (frame.address, frame.content, frame.pooled)))
        self._last = exposure
        return frame.read(self._first)
