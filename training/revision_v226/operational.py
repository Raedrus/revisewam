"""Host-side admission of operational repair evidence. Never relabel a task as A or B.

Registry authenticates the allocation and causal sources. The caller pins the
allocator and the exact signed inventory outside the learner. The recorder is
responsible for deriving the typed features from the declared sensor views and
checking actual command ownership. A tensor digest alone cannot prove either.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass, fields

import torch

from training.revision_v2.actuator import imagine
from training.revision_v2.contracts import DEST, PickupV2, check, digest, serial
from training.revision_v21.pools import Hand, PickupPrefix, Placement, detached
from training.revision_v21.rollout import State21
from training.revision_v22.archive import signature
from training.revision_v22.registry import Allocation, Registry, Source, authenticate, sha

from .qualification import Scope, require_qualified


VERSION = "rw226/operational/1"
LANES = {"FORECAST": "pickup", "SCORE": "placement", "FIXTURE": "placement",
         "EXTEND": "placement", "DYNAMICS": "actor"}


@dataclass(frozen=True, slots=True)
class PickupSample:
    prefix: PickupPrefix
    executed: PickupV2
    arrival: Hand

    def __post_init__(self):
        check(type(self.prefix) is PickupPrefix and type(self.arrival) is Hand
              and type(self.executed) is PickupV2 and len(self.prefix.pickup_key) == 1
              and len(self.arrival.image) == 1, "Require one pickup and its measured hand")
        command = self.prefix.localized_intent[0]
        check(torch.equal(command[-2:], command.new_tensor(self.executed.normalized()))
              and command[2] == command.new_tensor(self.executed.z * .001)
              and torch.equal(self.prefix.destination[0], command.new_tensor(DEST)),
              "Unexecuted argument or nonpublic goal")


@dataclass(frozen=True, slots=True)
class PlacementSample:
    packet: Placement
    # Receipt for an accepted PLACE invocation at the measured entry.
    invocation: str
    entry_valid: bool
    opening: bool | None
    withdrawal: bool | None
    seating: bool | None
    optical_scope: str | None = None

    def __post_init__(self):
        check(type(self.packet) is Placement and type(self.packet.arrival) is Hand
              and len(self.packet.arrival.image) == 1 and sha(self.invocation)
              and self.entry_valid is True, "No measured PLACE entry")
        check(all(type(y) in (bool, type(None)) for y in self.labels())
              and (self.withdrawal is None or self.opening is True)
              and (self.seating is None or self.withdrawal is True)
              and (self.optical_scope is None if self.seating is None else sha(self.optical_scope)),
              "Unmasked conditional outcome or unattested seat")

    def labels(self):
        return self.opening, self.withdrawal, self.seating


@dataclass(frozen=True, slots=True)
class TransitionSample:
    state: State21
    proposal: torch.Tensor
    applied: torch.Tensor
    successor: torch.Tensor
    fresh_visual: torch.Tensor | None
    exit_class: int | None

    def __post_init__(self):
        check(type(self.state) is State21 and len(self.state.q) == 1
              and self.state.valid.item() and not self.state.done.item(), "Not a factual transition")
        detached(self.proposal, (1, 8))
        detached(self.applied, (1, 9))
        detached(self.successor, (1, 9))
        check(torch.equal(imagine(self.state.q, self.proposal), self.applied),
              "Applied target differs from bounded proposal")
        if self.fresh_visual is not None:
            detached(self.fresh_visual, (1, 24))
        check(self.exit_class is None or type(self.exit_class) is int and self.exit_class in range(3),
              "Unknown transition endpoint")


PROJECTIONS = {"pickup": PickupSample, "placement": PlacementSample, "actor": TransitionSample}
CENSORED = {"pickup": {"no_hand", "transport_failed"},
            "placement": {"no_entry", "entry_unverified"}, "actor": {"missing_successor"}}


@dataclass(frozen=True, slots=True)
class Record:
    slot: str
    parent: str
    role: str
    view: str | None
    cutoff: int
    executed: int | None
    observed: int | None
    sample: PickupSample | PlacementSample | TransitionSample | None
    censored: str | None = None

    def __post_init__(self):
        check(sha(self.slot) and sha(self.parent) and self.role == "repair_fit"
              and type(self.cutoff) is int and self.cutoff > 0, "Wrong operational role or source")
        if self.censored is not None:
            check(self.sample is None and sha(self.view)
                  and any(self.censored in reasons for reasons in CENSORED.values())
                  and type(self.observed) is int and self.cutoff < self.observed
                  and (self.executed is None or type(self.executed) is int
                       and self.cutoff < self.executed < self.observed),
                  "Malformed censoring receipt")
        elif self.sample is None:
            check(self.executed is self.observed is None and (self.view is None or sha(self.view)),
                  "Missing projection carries a training target")
        else:
            check(type(self.sample) in PROJECTIONS.values() and sha(self.view)
                  and type(self.executed) is type(self.observed) is int
                  and self.cutoff < self.executed < self.observed, "Noncausal repair projection")


def _wire(x):
    """Hash names, schema, dtype, shape and detached values, never object identities."""
    if type(x) is torch.Tensor:
        check(x.device.type == "cpu" and x.dtype in (torch.float32, torch.bool, torch.long)
              and not x.requires_grad and torch.isfinite(x).all(), "Unsealed tensor or invalid value")
        return signature(x)
    if type(x) in (Record, PickupSample, PlacementSample, TransitionSample, Placement,
                   PickupPrefix, PickupV2, Hand, State21):
        return [type(x).__name__, {f.name: _wire(getattr(x, f.name)) for f in fields(x)}]
    check(type(x) in (int, float, str, bool, type(None)), "Unknown training field")
    return x


def payload(record):
    check(type(record) is Record, "Undeclared training record")
    return digest(serial([VERSION, _wire(record)]))


@dataclass(frozen=True, slots=True)
class Authority:
    """Pinned outside the supplied records. Deadline is absolute on the recorder clock."""
    allocator: bytes
    plan: str
    cycle: str
    bundle: str
    lane: str
    allocation: str
    head: str
    previous: str
    deadline: int
    optical_scope: str | None
    signature: bytes
    steps: int = 2
    lr: float = .001
    seed: int = 22601

    def __post_init__(self):
        check(type(self.allocator) is bytes and len(self.allocator) == 32
              and all(map(sha, (self.plan, self.cycle, self.bundle, self.allocation, self.head,
                                self.previous))) and self.lane in PROJECTIONS
              and type(self.deadline) is int and self.deadline > 0 and type(self.signature) is bytes
              and type(self.steps) is int and self.steps >= 2 and type(self.lr) is float
              and 0 < self.lr < 1 and type(self.seed) is int and 0 <= self.seed < 2 ** 63
              and (self.optical_scope is None or self.lane == "placement" and sha(self.optical_scope)),
              "Invalid repair authority")


def inventory(authority, book):
    check(type(authority) is Authority and type(book) is Registry and book.locked
          and not book.review and book.slots.keys() == book.sources.keys(), "Incomplete inventory")
    fields_ = asdict(authority)
    del fields_["signature"]
    fields_["allocator"] = authority.allocator.hex()
    return serial([VERSION, fields_, [(asdict(book.slots[k]), asdict(book.sources[k]))
                                      for k in sorted(book.slots)]])


def authorize(arm, bundle, authority, book, records, *, qualification=None):
    """Return detached authorized records, retaining every censored slot in order."""
    check(type(authority) is Authority and type(book) is Registry and arm in LANES
          and authority.lane == LANES[arm] and authority.bundle == bundle
          and (book.key, book.plan, book.root, book.previous, book.head) ==
              (authority.allocator, authority.plan, authority.allocation, authority.previous, authority.head),
          "Wrong model, lane or allocation")
    authenticate(authority.allocator, authority.signature, inventory(authority, book))
    check(type(records) is tuple and all(type(r) is Record for r in records), "Invalid repair batch")
    sources = book.authorize("repair_fit", "fit", authority.lane, tuple(r.slot for r in records),
                             cycle=authority.cycle, expected=authority.head)
    out = []
    seats = False
    for r, source in zip(records, sources, strict=True):
        a = book.slots[r.slot]
        check(type(a) is Allocation and type(source) is Source and source.slot == a.slot == r.slot
              and a.parent == r.parent and r.role == a.role == "repair_fit" and a.bundle == bundle
              and source.begun <= r.cutoff <= source.finished <= authority.deadline
              and (r.view in source.views if r.view is not None else not source.views)
              and source.payload == payload(r), "Altered source, parent, clock or observation")
        if r.censored is not None:
            check(r.censored in CENSORED[authority.lane] and r.observed <= source.finished
                  and source.state in ("complete", "abort"), "Wrong censoring lane or window")
        elif r.sample is None:
            check(source.state in ("interrupted", "abstain", "abort"), "Omitted complete projection")
        else:
            check(type(r.sample) is PROJECTIONS[authority.lane] and source.state in ("complete", "abort")
                  and r.observed <= source.finished, "Ineligible target or out-of-window observation")
            if type(r.sample) is PlacementSample and r.sample.seating is not None:
                seats = True
                check(r.sample.optical_scope == authority.optical_scope, "Unapproved seating scope")
        # CPU tensor storage can be mutable even in a frozen dataclass.
        clone = deepcopy(r)
        check(payload(clone) == source.payload, "Source changed during projection")
        out.append(clone)
    if seats:
        check(type(qualification) is tuple and len(qualification) == 2
              and type(qualification[0]) is Scope
              and qualification[0].identity() == authority.optical_scope, "Missing seating qualification")
        require_qualified(*qualification)
        held = {r.parent for r in qualification[1].references}
        check(held.isdisjoint(a.parent for a in book.slots.values()), "Qualification parent reused")
    return tuple(out)
