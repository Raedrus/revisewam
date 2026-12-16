"""I-02 prospective alternative, isolated from I-01 results and all real captures.

A soft partition divides each patch across learned regions. A shared scalar
readout predicts their relative importance. At neutral logits every patch
gets exactly one unit of weight. There is no additional global value vote.
"""

from copy import deepcopy
import math
import torch
from torch import nn
from torch.nn import functional as F
from training.revision_v22.contracts import ROOT, digest, load, check
from training.revision_v21.relabel import fingerprint
from training.revision_v226.reset import load_frozen
from training.world_model.models_v21 import FixtureEncoderV21
from .fixture import valid, Slots, convert
from .scope import PIN, REPORT, isolated_rng

PROTOCOL = ROOT / "plans/revision-v226-integration-pooling.json"
LOCK = "1dab8be4ce98401f83c2381fea355aa29401b8328f0025697abf4f45b701b294"


class Partition(nn.Module):
    def __init__(self):
        super().__init__()
        self.importance = nn.Linear(32, 1, bias=False)
        nn.init.zeros_(self.importance.weight)

    def forward(self, patches, region, value):
        n = len(patches)
        check(
            valid(patches, (n, 384, 64)) and valid(region, (n, 4, 64)) and valid(value, (n, 4, 32)),
            "Wrong regional support",
        )
        # Sum over slots is one on every patch. The shared map has no row ID.
        ownership = (patches @ region.mT / math.sqrt(64)).softmax(-1)
        masses = 4.0 * (3.0 * self.importance(value).tanh()).softmax(1)
        # Center before the reduction, avoiding numerical drift in neutral logits.
        gain = 1.0 + ownership @ (masses - 1.0)
        check(torch.isfinite(gain).all() and (gain > 0).all(), "Lost patch mass")
        return (patches * gain).mean(1) / gain.mean(1), gain


class NeutralStation(FixtureEncoderV21):
    def __init__(self):
        super().__init__()
        self.regional = Partition()

    def observe(self, local, context):
        n = len(local)
        check(
            n
            and valid(local, (n, 3, 128, 192))
            and valid(context, (n, 16, 24, 384))
            and not local.requires_grad
            and not context.requires_grad,
            "Detached fixture only",
        )

        def grid(x):
            return x.expand(n, -1, -1, -1).permute(0, 2, 3, 1)

        img = self.local(torch.cat((local, self.plane.expand(n, -1, -1, -1)), 1))
        low = F.avg_pool2d(img, 2).permute(0, 2, 3, 1)
        code = self.fuse(
            torch.cat((low, self.project(context), grid(self.context_xy)), -1)
        ).flatten(1, 2)
        finer = self.fine(torch.cat((img.permute(0, 2, 3, 1), grid(self.local_xy)), -1)).flatten(
            1, 2
        )
        query = (self.queries + self.coord(self.anchors.tanh()))[None].expand(n, -1, -1)
        coarse = self.coarse(query, code, code, need_weights=False)[0]
        fine = self.refine(query + coarse, finer, finer, need_weights=False)[0]
        region = coarse + fine
        value = self.slot(region)
        pooled, gain = self.regional(code, region, value)
        # A separate detached key keeps current values trainable without allowing
        # the next exposure to write its result back into the original key.
        return Slots(value.detach().clone(), value, self.pool(pooled)), gain

    def forward(self, local, context):
        return self.observe(local, context)[0].read()


def migrate(place):
    result = convert(place)
    with torch.random.fork_rng(devices=[]):
        station = NeutralStation()
    state = station.state_dict()
    old = place.fixture.state_dict()
    check(
        set(state) - set(old) == {"regional.importance.weight"} and set(old) <= set(state),
        "Mismatched transfer",
    )
    station.load_state_dict({**state, **old}, strict=True)
    result.fixture = station
    return result.eval().requires_grad_(False)


def _probe(grasp, old, n, g):
    seal = fingerprint(old)
    other = deepcopy(old)
    other.core = migrate(old.core)
    # Only artificial tensors. First and later entry use identical normalization.
    x = torch.rand(2 * n, 3, 128, 192, generator=g)
    t = torch.randn(2 * n, 16, 24, 384, generator=g)
    local, context = (x - old.background) * 4.0, t - old.reference
    code = torch.randn(2 * n, 4, generator=g)
    with torch.no_grad():
        orig = old.fixture(x, t)
        slots, weights = other.core.fixture.observe(local, context)
        check(torch.equal(weights, torch.ones_like(weights)), "Non-neutral initialization")
        check(
            torch.equal(slots.content, orig[0]) and torch.equal(slots.pooled, orig[1]),
            "Changed inherited content or pool",
        )
        before = old.query(code, orig)[0]
        after = other.query(code, slots.read())[0]
        error = (before - after).abs().amax(-1)
        first = Slots(*(x[:n] for x in (slots.address, slots.content, slots.pooled)))
        later = Slots(*(x[n:] for x in (slots.address, slots.content, slots.pooled)))
        combined, _ = later.read(first)
        check(
            torch.equal(combined[:, :, :32], first.address)
            and torch.equal(combined[:, :, 32:], later.content)
            and not torch.equal(first.content, later.content),
            "Identity or value did not survive",
        )
        check(fingerprint(old.core.reader) == fingerprint(other.core.reader), "Reader changed")
    layer = other.core.fixture.regional.importance.weight
    layer.requires_grad_(True)
    v = other.core.fixture(local[:n], context[:n])
    loss = other.query(code[:n], v)[0].square().mean()
    grad = torch.autograd.grad(loss, layer)[0]
    check(
        torch.isfinite(grad).all() and grad.norm() > 0 and fingerprint(old) == seal,
        "Gradient isolation",
    )
    return dict(
        parent=seal,
        converted=fingerprint(other),
        pairs=n,
        exact=int((error == 0).sum()),
        tested=2 * n,
        max_error=float(error.max()),
        numerical=bool(error.max() <= 1.0e-6),
        locked=n,
        gradient_norm=float(grad.norm()),
        legacy_pool_exact=True,
    )


def audit():
    check(digest(PROTOCOL) == LOCK, "New protocol required")
    c = load(PROTOCOL)
    check(
        c["predecessor"] == PIN
        and not any(c["permissions"].values())
        and c["prior_diagnostic"] == digest(REPORT / "diagnosis.json"),
        "Missing initial result",
    )
    for f, pin in c["sources"].items():
        check(digest(ROOT / f) == pin, "Changed source")
    g = torch.Generator().manual_seed(c["generator"])
    with isolated_rng(c["generator"]):
        members = load_frozen()
        rows = [
            dict(seed=seed, **_probe(grasp, old, c["pairs_per_seed"], g))
            for seed, (grasp, old) in zip(c["latent_seeds"], members, strict=True)
        ]
    return dict(
        scope="Separate generated-tensor numerical test. Zero optimization steps or historical images.",
        enrolled=False,
        promoted=False,
        measurements=0,
        model_selection=False,
        parents=rows,
        protocol=LOCK,
        passed_transfer=all(x["numerical"] for x in rows),
    )
