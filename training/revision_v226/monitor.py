"""Versioned, staged discrepancy monitor for one assigned attempt per parent.

The host pins each returned journal head before proceeding. Only signed sensor
readings can close a forecast. Censoring pauses the affected clock, never the
other clocks. The implementation makes no lifetime false-alarm guarantee.
"""
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from training.revision_v21.forks import durable
from training.revision_v22.contracts import check, digest, load, serial
from training.revision_v22.monitor import unit
from training.revision_v22.registry import Registry, authenticate, sha
from training.revision_v22.staged_monitor import Arrival, Pickup


VERSION = "rw226/staged/1"
CHANNELS = ("availability", "transport", "forecast", "opening", "withdrawal",
            "seating", "representation", "execution")


@dataclass(frozen=True, slots=True)
class Placement:
    packet: str
    opening: float
    withdrawal: float
    seating: float
    nested_seating: float
    execution: float

    def __post_init__(self):
        check(sha(self.packet) and all(map(unit, (self.opening, self.withdrawal,
              self.seating, self.nested_seating, self.execution))), "Invalid PLACE forecast")


@dataclass(frozen=True, slots=True)
class Outcome:
    start: int
    end: int
    evidence: str
    opening: bool | None
    withdrawal: bool | None
    seating: bool | None
    execution: bool | None
    status: str = "measured"

    def __post_init__(self):
        values = (self.opening, self.withdrawal, self.seating, self.execution)
        check(all(type(x) in (bool, type(None)) for x in values)
              and (self.withdrawal is None or self.opening is True)
              and (self.seating is None or self.withdrawal is True),
              "Ineligible conditional response")
        missing = (self.opening is None or self.execution is None
                   or (self.opening is True and self.withdrawal is None)
                   or (self.withdrawal is True and self.seating is None))
        if self.status == "refusal":
            check(values == (None, None, None, False), "Invalid refusal")
        else:
            check(self.status == ("outage" if missing else "measured"), "Unreported outage")


def signals(pickup, arrival, placement=None, outcome=None):
    """Conditional W|O and S|OW. Never score a skipped event as a failure."""
    def loss(p, y):
        return None if y is None else (p - float(y)) ** 2

    values = dict.fromkeys(CHANNELS)
    values["transport"] = loss(pickup.transport, arrival.transport)
    if arrival.hold is not None:
        check(arrival.hold < len(pickup.hold), "Hold outside forecast support")
        values["forecast"] = .5 * sum((p - float(i == arrival.hold)) ** 2
                                     for i, p in enumerate(pickup.hold))
    if arrival.admitted:
        check(type(placement) is Placement and type(outcome) is Outcome
              and placement.packet == arrival.evidence, "Unbound PLACE evidence")
        for k in ("opening", "withdrawal", "seating", "execution"):
            values[k] = loss(getattr(placement, k), getattr(outcome, k))
        if outcome.seating is not None:
            values["representation"] = values["seating"] - loss(placement.nested_seating,
                                                                 outcome.seating)
        reason = outcome.status
    else:
        check(placement is outcome is None, "PLACE after skipped admission")
        if arrival.transport is None or (arrival.transport and arrival.hold is None):
            reason = "outage"
        else:
            reason = "unattempted" if arrival.transport else "transport_failure"
    values["availability"] = float(not arrival.admitted or reason != "measured")
    return values, reason


class Clocks:
    """One bounded update per eligible parent. Keep the signed Brier difference in the log."""
    def __init__(self, reference, threshold, floor):
        check(set(reference) == set(CHANNELS)
              and all(unit(x) and 0 < x < 1 for x in reference.values())
              and type(floor) is int and floor > 0 and type(threshold) in (int, float)
              and 1 < threshold < float("inf"), "Invalid monitor rule")
        self.reference = dict(reference)
        self.threshold = threshold
        self.floor = floor
        self.grid = np.linspace(.1, .8, 12)
        self.wealth = {k: np.zeros_like(self.grid) for k in CHANNELS}
        self.counts = dict.fromkeys(CHANNELS, 0)
        self.totals = dict.fromkeys(CHANNELS, 0.)
        self.blocks = 0

    def update(self, values):
        check(set(values) == set(CHANNELS) and values["availability"] is not None,
              "Missing channel")
        xs = dict(values)
        if xs["representation"] is not None:
            xs["representation"] = (1 + xs["representation"]) / 2
        check(all(x is None or unit(x) for x in xs.values()), "Unbounded evidence")
        self.blocks += 1
        for k, x in xs.items():
            if x is None:
                continue
            self.counts[k] += 1
            self.totals[k] += values[k]
            theta = self.reference[k]
            self.wealth[k] = (1 + self.wealth[k]) * (1 + self.grid * (x - theta) / theta)
        scores = {k: float(w.mean()) for k, w in self.wealth.items()}
        ranking = sorted((k for k, n in self.counts.items() if n >= self.floor),
                         key=lambda k: (-scores[k], k))
        return dict(statistics=scores, ranking=ranking,
                    crossing=[k for k in ranking if scores[k] >= self.threshold],
                    eligible=dict(self.counts),
                    missing={k: self.blocks - n for k, n in self.counts.items()},
                    mean={k: self.totals[k] / n if n else None for k, n in self.counts.items()})


def witness(root, head, value):
    check(type(value) in (Arrival, Outcome), "Only sensor observations are witnessed")
    return serial([VERSION, root, head, type(value).__name__, asdict(value)])


class Monitor:
    """Replay a pinned, immutable journal. Timestamps are trusted host clock ticks."""
    @classmethod
    def begin(cls, path, book, *, allocator, allocation, sensor, model, cycle,
              reference, threshold, floor, conditional_nulls, spent=()):
        check(type(book) is Registry and not book.sources and not book.locked
              and book.key == allocator and book.root == allocation and type(sensor) is bytes
              and len(sensor) == 32 and sensor != allocator and type(conditional_nulls) is bool
              and sha(cycle) and sha(model), "Invalid monitoring authority")
        rows = tuple(book.slots.values())
        check(all((r.bundle, r.cycle, r.role, r.lane) == (model, cycle, "monitor", "monitor")
                  for r in rows), "Ineligible monitoring assignment")
        ids = [v for r in rows for v in (r.parent, r.slot, r.preparation)] + list(spent)
        check(all(map(sha, ids)) and len(ids) == len(set(ids)), "Repeated monitoring evidence")
        Clocks(reference, threshold, floor)
        spec = dict(schema=VERSION, code=digest(__file__), allocator=allocator.hex(),
                    allocation=allocation, sensor_key=sensor.hex(), model=model, cycle=cycle,
                    schedule=[(r.parent, r.slot) for r in rows], spent=ids,
                    start=book.stamp, threshold=threshold, reference=reference, floor=floor,
                    conditional_nulls=conditional_nulls, max_delay=len(rows), restarts=0,
                    tests=len(CHANNELS), censoring="pause_on_ineligible", lifetime_error=None)
        path = Path(path)
        path.mkdir(parents=True, exist_ok=False)
        durable(path / "plan.json", spec)
        return cls(path, digest(path / "plan.json"))

    def __init__(self, path, root):
        self.path = Path(path)
        self.root = root
        self._spec()

    def _spec(self):
        plan = self.path / "plan.json"
        check(not plan.is_symlink() and digest(plan) == self.root, "Unpinned monitor")
        spec = load(plan)
        check(spec["schema"] == VERSION and spec["code"] == digest(__file__), "Changed monitor")
        return spec

    def record(self, head, value, tick, signature=b""):
        check(type(value) in (Pickup, Arrival, Placement, Outcome)
              and type(signature) is bytes, "Unexpected packet")
        return self._read(head, dict(previous=head, kind=type(value).__name__,
                                     data=asdict(value), tick=tick, signature=signature.hex()))

    def inspect(self, head):
        return self._read(head)

    def _read(self, pin, append=None):
        spec = self._spec()
        clocks = Clocks(spec["reference"], spec["threshold"], spec["floor"])
        history, pending = [], []
        seen = set(spec["spent"])
        head, last = self.root, spec["start"]
        charged = 0
        alarm = False
        files = sorted(self.path.glob("*.record"))
        for i in range(len(files) + (append is not None)):
            check(not alarm and len(history) < len(spec["schedule"]), "Closed stream")
            parent, slot = spec["schedule"][len(history)]
            path = self.path / f"{i:08d}.record"
            if i < len(files):
                check(path == files[i] and not path.is_symlink(), "Missing stage")
                row = load(path)
                check(path.read_bytes() == serial(row), "Noncanonical stage")
            else:
                check(head == pin, "Stale journal")
                row = append
            kind = (Pickup, Arrival, Placement, Outcome)[len(pending)]
            tick = row["tick"]
            check(row["previous"] == head and row["kind"] == kind.__name__
                  and type(tick) is int and tick > last, "Stage or clock mismatch")
            data = row["data"]
            value = kind(**(dict(data, hold=tuple(data["hold"])) if kind is Pickup else data))
            if kind in (Arrival, Outcome):
                authenticate(bytes.fromhex(spec["sensor_key"]), bytes.fromhex(row["signature"]),
                             witness(self.root, head, value))
                check(type(value.start) is type(value.end) is int and last < value.start <= value.end < tick
                      and sha(value.evidence) and value.evidence not in seen, "Late or repeated evidence")
                if kind is Arrival and value.hold is not None:
                    check(value.hold < len(pending[0].hold), "Hold outside forecast support")
                seen.add(value.evidence)
            else:
                check(not row["signature"], "Witness in prediction")
                if kind is Pickup:
                    check(last < value.source_end < tick and value.packet not in seen, "Stale pickup")
                    seen.add(value.packet)
                    charged += 1
                else:
                    check(value.packet == pending[1].evidence, "Wrong arrival")
            last, head = tick, digest(serial(row))
            pending.append(value)
            if kind is Outcome or (kind is Arrival and not value.admitted):
                values, reason = signals(*pending)
                entry = dict(parent=parent, slot=slot, reason=reason, observations=head,
                             values=values, **clocks.update(values))
                history.append(entry)
                alarm = bool(entry["crossing"])
                pending = []
            if i == len(files):
                durable(path, row)
                return head
        check(head == pin, "Unpinned or truncated history")
        return dict(head=head, charged=charged, blocks=len(history), pending=bool(pending),
                    alarm=alarm, exhausted=len(history) == len(spec["schedule"]),
                    decision=None, history=history, spent=sorted(seen),
                    detector="conditional" if spec["conditional_nulls"] else "empirical")
