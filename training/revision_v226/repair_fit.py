"""Scoped repair training from original signed operational roles.

A returned fit is a local training artifact. No method here creates a C1
candidate. Each edit still needs its affected dependencies, qualification and
independent admission. EXTEND also needs a separately authorized historical
reread and refinement forecast. Only audit() constructs synthetic evidence.
"""
from copy import deepcopy
from dataclasses import dataclass, fields, replace

import torch
from torch.nn import functional as F

from training.revision_v2.actuator import imagine
from training.revision_v2.contracts import DEST, PickupV2, check, digest, serial
from training.revision_v21.fit_place import Evidence
from training.revision_v21.pools import Hand, PickupPrefix, Placement, detached
from training.revision_v21.relabel import HandExport, fingerprint
from training.revision_v21.rollout import ActionDynamics21, State21
from training.revision_v22.archive import signature
from training.revision_v22.discovery import SCOPES, group_mean
from training.revision_v22.forecast import RestrictedPrior, SceneResidual, observed_nll
from training.revision_v22.revision import distribution
from training.revision_v22.registry import Allocation, Registry, Source, authenticate, envelope, sha
from training.world_model.models_v21 import Place21, ResponseExtension21

from .operational import (Authority, LANES, PickupSample, PlacementSample, Record,
                          TransitionSample, authorize, inventory, payload)
from .qualification import require_qualified


@dataclass(frozen=True, slots=True)
class Parent:
    """Frozen operational components for one actuator skill and a sealed coarse support."""
    policy: str
    place: Place21
    forecast: SceneResidual
    dynamics: ActionDynamics21
    centers: torch.Tensor
    scale: torch.Tensor
    prior: RestrictedPrior

    def identity(self):
        check(sha(self.policy) and type(self.place) is Place21 and type(self.forecast) is SceneResidual
              and type(self.dynamics) is ActionDynamics21 and not self.dynamics.blind
              and not self.forecast.restricted and self.place.rectangular
              and self.place.score.interaction == "slots", "Wrong model components")
        check(type(self.prior) is RestrictedPrior and self.prior.valid.dtype == torch.bool
              and self.prior.valid.shape == (1, len(self.centers)) and self.prior.valid.any()
              and self.prior.network[-1].out_features == len(self.centers),
              "Incompatible frozen coarse prior")
        modules = (self.place, self.forecast, self.dynamics, self.prior)
        check(all(not m.training and all(not p.requires_grad and p.device.type == "cpu"
                  for p in m.parameters()) for m in modules), "Mutable parent")
        detached(self.centers, (len(self.centers), 4))
        detached(self.scale, (4,))
        check((self.scale > 0).all() and self.forecast.shape == (len(self.centers),)
              and len(self.centers) >= 2 and len(self.centers.unique(dim=0)) == len(self.centers),
              "Invalid old-code support")
        return digest(serial(["rw226/repair-parent/1", self.policy, self.dynamics.skill,
                              *(fingerprint(m) for m in modules), signature(self.centers, self.scale)]))

    @torch.no_grad()
    def coarse_prior(self, prefix):
        """One categorical axis over J old cells. Upstream features are never hand coordinates."""
        self.identity()
        probabilities = self.prior(prefix)[:, 0, :]
        distribution(probabilities)
        check(probabilities.shape == (len(prefix.pickup_key), len(self.centers))
              and torch.equal(probabilities > 0, self.prior.valid.expand_as(probabilities)),
              "Invalid prior support")
        return probabilities


def _owners(records):
    ids = {p: i for i, p in enumerate(sorted({r.parent for r in records}))}
    check(len(ids) >= 2, "Insufficient independent parents")
    return torch.tensor([ids[r.parent] for r in records])


def _balanced(loss, owner, use=None):
    check(loss.shape == owner.shape and torch.isfinite(loss).all(), "Invalid per-draw losses")
    if use is None:
        use = torch.ones_like(owner, dtype=torch.bool)
    return group_mean(loss, owner, use)


def _cat(cls, packets):
    return cls(*(torch.cat([getattr(x, f.name) for x in packets]) for f in fields(cls)))


def _forecast(parent, samples, owner):
    prefix = _cat(PickupPrefix, [x.prefix for x in samples])
    arrival = _cat(Hand, [x.arrival for x in samples])
    # Future measured hands enter only the detached target assignment.
    with torch.no_grad():
        cells = parent.centers / parent.scale
        codes = parent.place.reader(*arrival.triple())
        targets = torch.cdist(codes / parent.scale, cells).argmin(-1)
        prior = parent.coarse_prior(prefix)
    model = deepcopy(parent.forecast).requires_grad_(True)

    def loss():
        return _balanced(observed_nll(model(prefix, prior), targets), owner)

    return model, loss, {"observed_hands": len(samples), "cells_seen": len(targets.unique()),
                         "prior": fingerprint(parent.prior)}


def _placement(parent, arm, samples, owner):
    hand = _cat(Hand, [x.packet.arrival for x in samples])
    views = tuple(torch.cat([getattr(x.packet, k) for x in samples]) for k in ("local", "context"))
    effect = torch.cat([x.packet.predicted_place for x in samples])
    truth = torch.tensor([[float("nan") if y is None else float(y) for y in (*x.labels(), None)]
                          for x in samples])
    evidence = Evidence.from_fit(truth)
    known = truth[:, :3].isfinite()
    trainable = [contrast and len(owner[known[:, k]].unique()) >= 2
                 for k, contrast in enumerate(evidence.qualified)]
    check(any(trainable), "No supported conditional contrast")
    model = deepcopy(parent.place)
    if arm == "EXTEND":
        model = ResponseExtension21(model)

        def predict():
            return model(hand.triple(), views, effect)[0]
    else:
        # Only the locked four-dimensional reader output reaches SCORE/FIXTURE.
        with torch.no_grad():
            code = parent.place.reader(*hand.triple())
        for key in SCOPES[arm]:
            getattr(model, key).requires_grad_(True)

        def predict():
            return model.score(code, model.encode_fixture(*views), effect)

    def loss():
        logits = predict()
        terms = F.binary_cross_entropy_with_logits(logits, truth[:, :3].nan_to_num(), reduction="none")
        return sum(_balanced(terms[:, k], owner, known[:, k]) for k in range(3) if trainable[k])

    return model, loss, dict(known=list(evidence.totals), positive=list(evidence.positives),
                             trainable=trainable)


def _dynamics(parent, samples, owner):
    model = deepcopy(parent.dynamics).requires_grad_(True)
    check(all(x.state.skill == model.skill for x in samples), "Transition from a different skill")
    fresh = torch.tensor([x.fresh_visual is not None for x in samples])
    labeled = torch.tensor([x.exit_class is not None for x in samples])

    def loss():
        joints, features, exits = [], [], []
        for x in samples:
            dq, dv, logits = model(x.state, x.applied)
            joints.append(F.smooth_l1_loss(dq / model.scale, (x.successor - x.state.q) / model.scale))
            features.append(F.smooth_l1_loss(dv, x.fresh_visual - x.state.visual)
                            if x.fresh_visual is not None else dv.sum() * 0)
            exits.append(F.cross_entropy(logits, torch.tensor([x.exit_class]))
                         if x.exit_class is not None else logits.sum() * 0)
        return (_balanced(torch.stack(joints), owner)
                + _balanced(torch.stack(features), owner, fresh)
                + _balanced(torch.stack(exits), owner, labeled))

    return model, loss, dict(transitions=len(samples), exposures=int(fresh.sum()), exits=int(labeled.sum()))


@dataclass(frozen=True, slots=True)
class Fit:
    module: torch.nn.Module
    seal: str
    report: dict
    report_seal: str

    def verify(self):
        check(not self.module.training and not any(p.requires_grad for p in self.module.parameters())
              and self.seal == fingerprint(self.module), "Changed fitted module")
        check(digest(serial(self.report)) == self.report_seal, "Changed fit receipt")

    def export_statement(self, authority, qualification):
        """An independent host signs only the exact fit it observed and verified."""
        self.verify()
        check(type(self.module) is ResponseExtension21, "No extension reader")
        check(type(authority) is Authority and type(qualification) is tuple and len(qualification) == 2
              and self.report["arm"] == "EXTEND" and self.report["role"] == "repair_fit"
              and self.report["lane"] == authority.lane == "placement"
              and self.report["head"] == authority.head and self.report["allocation"] == authority.allocation
              and self.report["parent"] == authority.bundle and self.report["model"] == self.seal
              and self.report["counts"]["trainable"] == [True, True, True]
              and authority.optical_scope == qualification[0].identity(),
              "INSUFFICIENT: qualified placement fit required for hand export")
        instrument = require_qualified(*qualification)
        return serial(["rw226/hand-export/1", self.report_seal, self.seal, instrument,
                       digest(authority.signature)])

    def export_hand(self, *, parent=None, authority=None, book=None, records=None,
                    qualification=None, attestation=None):
        """No unsigned or release-only shortcut from placement into historical A."""
        statement = self.export_statement(authority, qualification)
        check(type(parent) is Parent and parent.identity() == authority.bundle
              and parent.policy == qualification[0].policy and type(attestation) is bytes
              and fingerprint(self.module.base) == fingerprint(parent.place),
              "INSUFFICIENT: missing fit attestation or mismatched policy")
        authenticate(authority.allocator, attestation, statement)
        rows = authorize("EXTEND", authority.bundle, authority, book, records, qualification=qualification)
        check(self.report["sources"] == [book.sources[r.slot].payload for r in rows],
              "Detached export sources")
        for k in range(3):
            observed = [(r.parent, r.sample.labels()[k]) for r in rows
                        if r.sample is not None and r.sample.labels()[k] is not None]
            check(len({p for p, _ in observed}) >= 2 and {y for _, y in observed} == {False, True}
                  and len(observed) == self.report["counts"]["known"][k]
                  and sum(y for _, y in observed) == self.report["counts"]["positive"][k],
                  "INSUFFICIENT: missing signed contrast for hand export")
        return HandExport(self.module)


def fit(arm, parent, authority, book, records, *, qualification=None):
    """Run a fixed signed budget. Owner IDs are reduction weights only."""
    check(type(parent) is Parent and arm in LANES, "Unknown training scope")
    bundle = parent.identity()
    admitted = authorize(arm, bundle, authority, book, records, qualification=qualification)
    active = [r for r in admitted if r.sample is not None
              and (type(r.sample) is not PlacementSample or r.sample.opening is not None)]
    owner = _owners(active)
    samples = [r.sample for r in active]
    if any(type(x) is PlacementSample and x.seating is not None for x in samples):
        check(qualification[0].policy == parent.policy, "Different qualified actuator policy")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(authority.seed)
        if arm == "FORECAST":
            model, loss, counts = _forecast(parent, samples, owner)
        elif arm == "DYNAMICS":
            model, loss, counts = _dynamics(parent, samples, owner)
        else:
            model, loss, counts = _placement(parent, arm, samples, owner)
    writes = set(SCOPES.get(arm, ()))
    writable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    allowed = {k for k, _ in model.named_parameters() if not writes or k.split(".")[0] in writes}
    check(writable and set(writable) == allowed, "Out-of-scope optimizer")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    # No weight decay on masked output rows.
    optimizer = torch.optim.Adam(writable.values(), lr=authority.lr)
    model.train()
    for _ in range(authority.steps):
        optimizer.zero_grad(set_to_none=True)
        total = loss()
        check(torch.isfinite(total), "Invalid loss")
        total.backward()
        torch.nn.utils.clip_grad_norm_(writable.values(), 1., error_if_nonfinite=True)
        optimizer.step()
    model.eval().requires_grad_(False)
    counts_changed = {k: int((v != before[k]).sum()) for k, v in model.state_dict().items()
                      if not torch.equal(v, before[k])}
    changed = set(counts_changed)
    if arm in ("SCORE", "FIXTURE", "EXTEND"):
        # Several outcome heads share a tensor. Masking must preserve each
        # untrained output row, even when the other rows receive gradients.
        inactive = ~torch.tensor(counts["trainable"])
        head = model.coeff if arm == "EXTEND" else model.score.output
        for k, tensor in head[-1].named_parameters():
            key = ("coeff" if arm == "EXTEND" else "score.output") + f".{len(head)-1}.{k}"
            check(torch.equal(tensor.reshape(3, -1)[inactive], before[key].reshape(3, -1)[inactive]),
                  "Masked output head changed")
    check(changed and changed <= allowed and (not writes or writes == {k.split(".")[0] for k in changed})
          and parent.identity() == bundle, "Missing root update or changed frozen component")
    seal = fingerprint(model)
    report = dict(arm=arm, role="repair_fit", lane=authority.lane, parent=bundle, model=seal,
                  allocation=authority.allocation, head=authority.head, steps=authority.steps,
                  charged=len(admitted), used=len(active), parents=len(owner.unique()),
                  counts=counts, changed_parameters=sum(counts_changed.values()),
                  changed_blocks=sorted({k.split(".")[0] for k in changed}),
                  sources=[book.sources[r.slot].payload for r in admitted], c1_ready=False)
    return Fit(model, seal, report, digest(serial(report)))


# Synthetic integration fixture. These authorities and examples have no operational standing.
def _id(*parts):
    return digest(serial(["rw226/synthetic-repair-fixture", *parts]))


def _synthetic_parent():
    place, forecast, dynamics = Place21(), SceneResidual((4,)), ActionDynamics21(0)
    prior = RestrictedPrior(torch.ones(1, 4, dtype=torch.bool))
    for m in (place, forecast, dynamics, prior):
        m.eval().requires_grad_(False)
    hand = _synthetic_hand(4)
    centers = place.reader(*hand.triple())
    return Parent(_id("policy"), place, forecast, dynamics, centers, centers.std(0).clamp_min(.01), prior)


def _synthetic_hand(n=1):
    return Hand(torch.rand(n, 3, 128, 128), torch.rand(n, 4, 5), torch.randn(n, 16, 384))


def _synthetic_sample(lane, i):
    if lane == "pickup":
        a = PickupV2((i % 3 - 1) * 12, 13)
        goal = torch.tensor([[.3, .1, .013, 0., *a.normalized().tolist()]])
        prefix = PickupPrefix(torch.randn(1, 12288), goal, torch.tensor([DEST]),
                              torch.randn(1, 4) * .05, torch.randn(1, 64), torch.randn(1, 64))
        return PickupSample(prefix, a, _synthetic_hand())
    if lane == "placement":
        packet = Placement(_synthetic_hand(), torch.rand(1, 3, 128, 192), torch.randn(1, 16, 24, 384),
                           torch.randn(1, 64))
        o, w = [(True, True), (True, False), (False, None), (None, None)][i % 4]
        return PlacementSample(packet, _id("applied", i), True, o, w, None)
    q = torch.tensor([[0., -.3, 0., -1.5, 0., 1., 0., .02, .02]])
    z = torch.zeros(1, dtype=torch.long)
    state = State21(0, torch.randn(1, 1, 64), q[:, None].repeat(1, 5, 1), q, z, z,
                    torch.randn(1, 24), torch.randn(1, 8), torch.randn(1, 6),
                    torch.zeros(1, 4, dtype=torch.bool), z, ~z.bool(), z.bool(), torch.randn(1, 64))
    proposed = torch.randn(1, 8) * .01
    applied = imagine(q, proposed)
    return TransitionSample(state, proposed, applied, q + .4 * (applied - q),
                            torch.randn(1, 24) if i % 2 == 0 else None, i % 3)


def _fixture(parent, lane, *, sample_factory=_synthetic_sample, optical_scope=None):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    host = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(_id("test-allocator")))
    bundle, plan, cycle = parent.identity(), _id("plan", lane), _id("cycle")
    # Two starts share a parent. An interrupted assignment has no fabricated packet.
    rows = tuple(Allocation(_id(lane, i), _id(lane, "parent", max(0, i - 1)), "repair_fit",
                            lane, cycle, bundle, _id(lane, "prep", i)) for i in range(8))
    zero = "0" * 64
    book = Registry(host.public_key().public_bytes_raw(), plan, zero, 1, rows,
                    host.sign(envelope("allocation", plan, zero, 1, rows)))
    records = []
    for i, a in enumerate(rows):
        t = 10 * (i + 1)
        sample = sample_factory(lane, i) if i != 7 else None
        view = _id("view", lane, i) if sample else None
        record = Record(a.slot, a.parent, a.role, view, t + 1, t + 2 if sample else None,
                        t + 4 if sample else None, sample)
        source = Source(a.slot, "complete" if sample else "interrupted", t, t + 5, payload(record),
                        (view,) if view else (), (int(view[:16], 16),) if view else ())
        book.ingest(source, t + 6, host.sign(envelope("source", plan, book.head, t + 6, (source,))))
        records.append(record)
    book.freeze(book.head)
    auth = Authority(book.key, plan, cycle, bundle, lane, book.root, book.head, zero, 90, optical_scope, b"")
    return replace(auth, signature=host.sign(inventory(auth, book))), book, tuple(records)


def audit():
    """Exercise real model components only on synthetic signed practice. Return portable JSON."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(22601)
        parent = _synthetic_parent()
        original = parent.identity()
        results = {}
        for lane in sorted(set(LANES.values())):
            cohort = _fixture(parent, lane)
            for arm in (k for k, v in LANES.items() if v == lane):
                trained = fit(arm, parent, *cohort)
                trained.verify()
                results[arm] = dict(trained.report)
                if arm == "EXTEND":
                    try:
                        trained.export_hand()
                    except ValueError as exc:
                        check("INSUFFICIENT" in str(exc), "Unexpected export failure")
                        results[arm].update(hand_export=None, hand_export_status="INSUFFICIENT")
                    else:
                        raise AssertionError("Release-only extension exported a hand reader")
        check(parent.identity() == original, "Parent changed")
    return dict(schema="rw226/operational-audit/1", synthetic_only=True, promoted=False,
                operational_fits=0, seating_authority=False, updates=results,
                pending="Dependency rebuilds, historical reread for EXTEND, qualification and C1 admission.")
