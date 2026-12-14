"""One sensor event definition for supervision, execution and evaluation.

Action k observes q[k] and produces q[k+1]. Event times index observations.
No task grade, scene metadata, model or teacher in this module.
"""
from dataclasses import dataclass, asdict
import numpy as np
from training.revision_v2.contracts import check
from training.revision_v2.feedback import lift_ok
from training.revision_v2.sensors import tip_pose

VERSION = "21.1"
GAP = .045


@dataclass
class OpeningMemory:
    closed_seen: bool = False
    request_pending: bool = False
    opened_once: bool = False
    previous_target: float | None = None

    def step(self, before, target, after):
        """Call once *after* observing the outcome of an accepted command."""
        check(np.isfinite([before, target, after]).all(), "Missing response")
        self.closed_seen |= bool(before < GAP)
        request = bool(before < GAP and target >= GAP)
        self.request_pending |= request
        self.previous_target = float(target)
        if self.closed_seen and self.request_pending and after >= GAP:
            self.opened_once, self.request_pending = True, False
        return request


@dataclass(frozen=True)
class Event:
    value: bool | None
    tick: int | None
    reason: str
    eligible: bool = True


def masked(reason):
    return Event(None, None, reason, False)


@dataclass(frozen=True)
class EventRecord21:
    L: Event
    C: Event
    A: Event
    D: Event
    O: Event
    H: Event
    W: Event
    S: Event
    Y: Event
    visual: str
    place_entry: int | None
    dips: tuple
    version: str = VERSION

    def pack(self):
        return asdict(self)


def reduce_events(m, info, visual="u"):
    """Only time-indexed encoders, accepted actions, skill boundaries and RGB call."""
    check(visual in ("s", "m", "u"), "Visual call")
    q, u, stages = (m[k] for k in ("q", "targets", "stage"))
    n = len(u)
    check(q.shape == (n+1, 9) and u.shape == (n, 9) and stages.shape == (n,)
          and np.isfinite(q).all() and np.isfinite(u).all()
          and np.all((0 <= stages) & (stages <= 3)) and np.all(np.diff(stages.astype(int)) >= 0),
          "Broken sensor alignment")
    b, status = info["boundaries"], info["status"]
    fault = status in ("sensor_fault", "interrupted", "missing")
    veto = status.startswith(("abort_", "timeout_")) or status in ("abstain", "arrival_failed", "lift_failed")
    t = b.get("lift")
    L = Event(lift_ok(q[t]) if t is not None else (None if fault else False), t if t is not None else n, "lift_encoders")
    carry = np.flatnonzero(stages == 1)
    C = (Event(True, int(carry[0])+1, "dispatched") if carry.size else
         Event(None if fault else False, n, "no_carry")) if L.value else masked("no_lift")
    A = Event(info.get("arrived"), b.get("arrival", n), "sensor_handoff") if C.value else masked("no_carry")
    p = np.flatnonzero(stages == 2)
    entry = info.get("place_entry", int(p[0]) if p.size else None)
    check(not p.size or p[0] == entry, "PLACE entry mismatch")
    D = O = H = W = S = masked("no_place")
    dips = ()
    if entry is not None and A.value is True:
        gaps = q[:, 7:].sum(1, dtype=np.float64)
        targets = u[:, 7:].sum(1, dtype=np.float64)
        mem = OpeningMemory()
        req = opened = None
        for i in p.tolist():
            if mem.step(gaps[i], targets[i], gaps[i+1]) and req is None:
                req = i
            if mem.opened_once and opened is None:
                opened = i+1
        end = int(p[-1])+1 if p.size else entry
        D = Event(True, req, "request") if req is not None else Event(None if fault else False, end, "no_request")
        if opened is None:
            inconsistent = req is not None or bool(np.any(gaps[p+1] >= GAP))
            O = Event(None if inconsistent or fault else False, end,
                      "unconfirmed_or_unrequested" if inconsistent else "missing" if fault else "withheld")
            H = W = S = masked("no_confirmation")
        else:
            O = Event(True, opened, "encoder_crossing")
            dips = tuple((np.flatnonzero((gaps[opened:-1] >= GAP) & (gaps[opened+1:] < GAP)) + opened + 1).tolist())
            settled = (status == "withdrawn" and b.get("withdrawal") == end and
                       b.get("settled") == n and n-end == 45 and np.all(stages[end:] == 3)
                       and np.all(u[end:] == u[end-1]))
            H = (Event(False, dips[0], "dip") if dips else
                 Event(True if settled else None, n, "held" if settled else "incomplete"))
            if veto or info.get("assistance", 0):
                W = Event(False, n, "abort_or_assistance")
            elif not settled:
                W = Event(None, n, "incomplete_settlement")
            else:
                clear = bool(gaps[-1] >= GAP and tip_pose(q[-1])[0][2] >= .090)
                W = Event(clear, n, "clear" if clear else "reclosed" if gaps[-1] < GAP else "tip_low")
            S = (Event({"s": True, "m": False, "u": None}[visual], n, "settled_rgb")
                 if W.value else masked("no_clear_withdrawal"))
    chain = (L,C,A,O,W,S)
    if veto or info.get("assistance", 0) or any(x.value is False for x in chain):
        Y = Event(False, n, "execution_failure" if veto or info.get("assistance", 0) else
                  next(x.reason for x in chain if x.value is False))
    elif all(x.value is True for x in chain):
        Y = Event(True, n, "sensor_complete")
    else:
        Y = Event(None, n, "missing_evidence")
    return EventRecord21(L,C,A,D,O,H,W,S,Y,visual,entry,dips)
