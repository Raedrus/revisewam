"""One observation → one locked menu → at most one selected invocation and receipt.

No actuator or simulator is imported. The only writer supplied here is an offline test
double. The frozen BC05/P1 bank has no independently admitted interior region.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np

from training.revision_v2.contracts import DEST, TICKS, PickupV2, ControlV2, array, check, digest, serial
from training.revision_v2.feedback import lift_ok
from training.revision_v2.features import wrist_points
from training.revision_v2.handoff import arrival
from training.revision_v2.policy import pack, unpack
from training.revision_v2.sensors import images, tip_pose
from training.revision_v21.events import OpeningMemory
from training.revision_v21.invocation import START, SWITCH, CONTINUE, WIDTH
from training.revision_v22.contracts import PANEL
from training.revision_v22.controller import bounded
from training.revision_v22.decision import Option
from training.revision_v22.events import SKILLS
from training.revision_v22.planning import Ledger
from training.revision_v22.registry import authenticate, sha

from . import boundary
from .journal import Receipt


def canonical_key(o):
    check(type(o) is Option, "Unknown option")
    return (SKILLS.index(o.skill), o.intent.x if o.intent else 0.,
            o.intent.z if o.intent else 0., not o.resume)


def _validate_value(value, reason):
    if reason is None:
        check(type(value) in (int, float) and math.isfinite(value) and value <= 1,
              "Missing or invalid value")
    else:
        check(type(reason) is str and reason.strip() and value is None, "Ambiguous veto")


def choose(options, forecasts, rejected, *, terminal=False):
    """Exact ties follow the published physical ordering. No epsilon or index bias."""
    n = len(options)
    check(type(terminal) is bool and n and n == len(forecasts) == len(rejected)
          and len({canonical_key(o) for o in options}) == n, "Incomplete or duplicate menu")
    usable = []
    for k, (value, reason) in enumerate(zip(forecasts, rejected, strict=True)):
        _validate_value(value, reason)
        if reason is None and value > 0:
            usable.append(k)
    if terminal or not usable:
        return None, "STOP" if terminal else "ABSTAIN"
    k = min(usable, key=lambda i: (-forecasts[i], canonical_key(options[i])))
    return k, options[k].skill


@dataclass(frozen=True, slots=True)
class Estimate:
    value: float | None
    reason: str | None
    forecast: dict


@dataclass(frozen=True, slots=True)
class CalibrationScope:
    """Pinned by the consuming plan, never read from a calibration packet."""
    plan: str
    ancestry: str
    preprocessing: str
    family: str
    registration_key: bytes
    calibration_key: bytes

    def identity(self):
        check(all(sha(k) for k in (self.plan, self.ancestry, self.preprocessing))
              and self.family in ("free", "flat2")
              and all(type(k) is bytes and len(k) == 32
                      for k in (self.registration_key, self.calibration_key))
              and self.registration_key != self.calibration_key, "Invalid calibration scope")
        return digest(serial([self.plan, self.ancestry, self.preprocessing, self.family,
                              self.registration_key.hex(), self.calibration_key.hex()]))


@dataclass(frozen=True, slots=True)
class RegionEvidence:
    """Attested support is limited to a subset of each independently tested rectangle.

    The consuming registration supplies the trusted scope and verified ancestry.
    This interface provides no authority for collection or physical execution.
    """
    scope: str
    model: str
    actor: str
    validation: str
    regions: tuple  # ((tested rectangle, supported rectangle), ...)
    signature: bytes

    def message(self):
        return serial(["rw226/interior/1", self.scope, self.model, self.actor,
                       self.validation, self.regions])

    def verify(self, scope, model, actor):
        check(type(scope) is CalibrationScope and sha(self.validation) and
              (self.scope, self.model, self.actor) == (scope.identity(), model, actor),
              "Wrong calibration scope or decoder")
        check(type(self.regions) is tuple and self.regions, "Missing region support")
        for pair in self.regions:
            check(type(pair) is tuple and len(pair) == 2 and
                  all(type(r) is tuple and len(r) == 4 and
                      all(type(x) in (float, int) for x in r) for r in pair), "Invalid region")
            (left, right, low, high), (x0, x1, z0, z1) = pair
            check(-12 <= left <= x0 < x1 <= right <= 32 and
                  13 <= low <= z0 < z1 <= high <= 17, "Support outside tested region")
        return authenticate(scope.calibration_key, self.signature, self.message())

    def admits(self, a):
        return any(lo <= a.x <= hi and bottom <= a.z <= top
                   for _, (lo, hi, bottom, top) in self.regions)


def _wire(o, option, goal, pixel, mode):
    j = SKILLS.index(option.skill)
    a, b = ((0, 1), (1, 2), (3, 2))[j]
    frame = images(o.workspace, o.wrist)
    p = ControlV2(o.history, o.previous, frame[b], frame[a], o.tick, o.exposure,
                  j, np.frombuffer(goal, "<f4"))
    return bytes([mode]) + pack(p, pixel)


class Controller:
    """Single attempt, including independent cold entry. No reset or goal argument."""

    def __init__(self, policy, actor, writer, journal, *, panel=PANEL, budget=sum(TICKS),
                 support=None, scope=None):
        check(type(budget) is int and 0 < budget <= sum(TICKS), "Invalid budget")
        self.panel = boundary.canonical_panel(panel)
        self.policy, self.actor, self.writer, self.book = policy, actor, writer, journal
        self.model, self.decoder = policy.identity, actor.identity
        check(all(type(s) is str and len(s) == 64 and bytes.fromhex(s).hex() == s
                  for s in (self.model, self.decoder)), "Unbound model")
        self.calibration = None
        self.interior = frozenset()
        if support is not None:
            check(type(support) is RegionEvidence, "Unsigned region support")
            self.calibration = support.verify(scope, self.model, self.decoder)
            self.interior = frozenset(a for a in self.panel if support.admits(a))
        self.ledger, self.opening = Ledger(budget), OpeningMemory()
        self.closed, self.finish, self.severe = False, False, 0
        self.goal = self.pixel = self.next_key = self.terminal = None

    def step(self, obs):
        check(not self.closed, "Attempt closed")
        self.closed = True  # fail closed even on interruption or a reentrant call
        tick = sum(self.ledger.issued)
        try:
            o = boundary.lock(obs)
            check(o.tick == tick and (tick == 0 or o.key() == self.next_key), "Stale observation")
            check(not self.finish or o.tick == o.exposure, "Finish requires synchronized refresh")
            return self._step(o)
        except Exception as error:
            self.book.append("fault", tick, dict(error=type(error).__name__, reason=str(error)))
            raise

    def _step(self, o):
        ledger = self.ledger
        options = ledger.offers(self.panel)
        fresh = o.exposure == o.tick
        forced = self.terminal or ("budget_exhausted" if not ledger.remaining else None)
        pickup = None
        if not forced and fresh and not ledger.issued[0] and o.history[-1, 7:].sum() >= .045:
            try:
                pickup = boundary.localize(o)
            except ValueError:
                pass  # no pickup evidence, keep the measured downstream entry checks
        station = np.asarray(DEST, "<f4").tobytes()
        goals = tuple(self.goal if opt.resume else station if opt.intent is None else
                      pickup.goal(opt.intent) if pickup else None for opt in options)
        check(self.policy.identity == self.model and self.actor.identity == self.decoder,
              "Model or decoder substitution")
        if forced:
            estimates = [Estimate(None, forced, {}) for _ in options]
        else:
            estimates = list(self.policy.evaluate(o, ledger, options, goals, pickup))
        check(len(estimates) == len(options) and
              all(type(row) is Estimate and type(row.forecast) is dict for row in estimates),
              "Missing forecasts")
        reasons, scores = [], []
        for option, goal, estimate in zip(options, goals, estimates, strict=True):
            _validate_value(estimate.value, estimate.reason)
            reason = ledger.veto(option, fresh)
            if not reason and not option.resume:
                if option.skill == "GRASP":
                    if goal is None:
                        reason = "sensor_entry"
                    elif option.intent not in PANEL and option.intent not in self.interior:
                        reason = "unqualified_interior"
                elif option.skill == "CARRY" and not lift_ok(o.history[-1]):
                    reason = "sensor_entry"
                elif option.skill == "PLACE" and arrival(o.wrist, o.history[-1]) is not True:
                    reason = "sensor_entry"
            reason = reason or estimate.reason
            reasons.append(reason)
            scores.append(None if reason is not None else estimate.value)
        k, skill = choose(options, scores, reasons, terminal=bool(forced))
        wire = menu = None
        if pickup:
            n = len(self.panel)
            menu = boundary.encode_menu(self.panel, goals[:n], [r is None for r in reasons[:n]])
        if k is not None:
            option, goal = options[k], goals[k]
            mode = CONTINUE if option.resume else (SWITCH if sum(ledger.issued) else START)
            pixel = self.pixel if option.resume else (
                pickup.pixels if option.intent else wrist_points(o.wrist))
            wire = _wire(o, option, goal, pixel, mode)
        d = dict(observation=o.key(), tick=o.tick, exposure=o.exposure, model=self.model,
                 actor=self.decoder, calibration=self.calibration, ledger=digest(serial(asdict(ledger))),
                 public_goal=list(DEST),
                 options=[asdict(x) for x in options], estimates=[asdict(x) for x in estimates],
                 goals=[g.hex() if g else None for g in goals], menu=menu.hex() if menu else None,
                 scores=scores, veto=reasons, selected=k, skill=skill,
                 reason=forced or ("no_supported_positive_option" if k is None else None),
                 goal=None if k is None else goal.hex(), wire=digest(wire) if wire else None)
        decision = self.book.append("decision", o.tick, d)
        if k is None:
            return d
        check(decision == self.book.head and self.actor.identity == self.decoder,
              "Unacknowledged decision or changed actor")
        packet, entry = unpack(wire[1:])
        check(wire[0] == mode and packet.goal.tobytes() == goal
              and packet.stage == SKILLS.index(option.skill),
              "Decoder input mismatch")
        raw, signature = self.actor.predict(packet, entry, mode)
        check(signature == d["wire"] == digest(bytes([mode]) + pack(packet, entry))
              and self.actor.identity == self.decoder, "Decoder substitution")
        raw = boundary.frozen(array(raw, (WIDTH,)))
        target, guard = bounded(o.history[-1], raw, self.severe if option.resume else 0)
        proposal = self.book.append("proposal", o.tick, dict(
            decision=decision, wire=signature, actor=self.decoder, mode=mode, raw=raw.tolist(),
            events=raw[64:88].reshape(8, 3).tolist(), guard=guard, target=target.tobytes().hex()))
        check(proposal == self.book.head and proposal != decision, "Unacknowledged proposal")
        if guard["veto"]:
            self.book.append("veto", o.tick, dict(proposal=proposal, reason=guard["veto"]))
            return d
        receipt = self.writer(o.tick, proposal, target.tobytes())
        check(type(receipt) is Receipt and type(receipt.tick) is int and receipt.tick == o.tick
              and receipt.proposal == proposal and type(receipt.readback) is bytes
              and receipt.readback == target.tobytes(), "Lost or stale acknowledgement")
        nxt = boundary.lock(receipt.observed)
        nxt.follows(o, target)
        check(nxt.previous.tobytes() == receipt.readback, "Wrong applied bytes")
        self.next_key = nxt.key()
        self.book.append("applied", o.tick, dict(proposal=proposal, readback=receipt.readback.hex(),
                                               q=nxt.history[-1].tolist(), next=self.next_key))
        if option.skill == "PLACE":
            self.opening.step(*(v[7:].sum(dtype=np.float64)
                                for v in (o.history[-1], target, nxt.history[-1])))
        self.finish = guard["event"] == 1
        self.ledger = ledger.accepted(option, self.finish, self.opening.opened_once)
        self.goal, self.pixel, self.severe = goal, boundary.frozen(pixel), guard["severe"]
        if self.finish and option.skill == "PLACE":
            cleared = self.opening.opened_once and tip_pose(nxt.history[-1])[0][2] >= .090
            self.terminal = "withdrawal_evidence" if cleared else "forced_place_exit_without_evidence"
        self.closed = False
        return d
