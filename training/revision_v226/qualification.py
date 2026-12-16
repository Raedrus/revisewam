"""Independent, fail-closed qualification of the frozen sensor instruments.

Only the host checks assignments and independent blind references. Neither
those references nor the challenge report are placement training labels.
The deployment manifest pins the challenge, reference key and instrument.
"""

from collections import Counter
from dataclasses import asdict, dataclass

from training.revision_v22.contracts import check, digest, serial
from training.revision_v22.registry import authenticate, sha

FAMILIES = ("free", "flat2")
STRATA = frozenset(
    (
        "pose_matched",
        "occlusion",
        "empty",
        "lighting",
        "fine_height",
        "rotation",
        "withdrawal_failure",
    )
)
CALLS = ("s", "m", "u")


@dataclass(frozen=True, slots=True)
class Reference:
    parent: str
    view: str
    live: bool
    offset: float | None
    clear: bool | None
    strata: tuple[str, ...]
    failure: str | None
    answer: str

    def __post_init__(self):
        check(
            sha(self.parent)
            and sha(self.view)
            and type(self.live) is bool
            and type(self.clear) in (bool, type(None))
            and self.answer in CALLS
            and type(self.strata) is tuple
            and set(self.strata) <= STRATA
            and len(self.strata) == len(set(self.strata)),
            "Invalid blind reference",
        )
        check(
            (self.live and type(self.offset) in (float, int) and -12 <= self.offset <= 32)
            or (not self.live and self.offset is None and self.clear is None),
            "Invalid optical stratum",
        )
        check(
            (
                self.failure is None
                or (
                    self.answer == "m"
                    and self.failure in ("perch", "escape", "rotation", "empty", "unresolved")
                )
            ),
            "No inferred geometric truth",
        )


@dataclass(frozen=True, slots=True)
class Scope:
    family: str
    plan: str
    roster: str
    reviewer: str
    calibration: str
    preprocessing: str
    policy: str
    reference_key: bytes
    lock_key: bytes

    def __post_init__(self):
        check(
            self.family in FAMILIES
            and all(
                sha(getattr(self, k))
                for k in ("plan", "roster", "reviewer", "calibration", "preprocessing", "policy")
            )
            and all(type(k) is bytes and len(k) == 32 for k in (self.reference_key, self.lock_key))
            and self.reference_key != self.lock_key,
            "Invalid or shared qualification authority",
        )

    def identity(self):
        record = asdict(self)
        for k in ("reference_key", "lock_key"):
            record[k] = record[k].hex()
        return digest(serial(record))


@dataclass(frozen=True, slots=True)
class Certificate:
    references: tuple[Reference, ...]
    calls: tuple[tuple[str, str], ...]
    reference_signature: bytes
    call_signature: bytes


def roster(records):
    # Bind exact role, geometry band and anonymous pixels before interpreting them.
    return digest(serial([(r.parent, r.view, r.live, r.offset, r.strata) for r in records]))


def message(scope, kind, rows):
    return serial(["rw226/optical/1", scope.identity(), kind, rows])


def summarize(rows):
    # Evaluate the prespecified pair at the independent parent level.
    known = [(r, y) for r, y in rows if r.answer != "u" and y != "u"]
    correct = sum(r.answer == y for r, y in known)
    false = sum(r.answer == "m" and y == "s" for r, y in known)
    counts = Counter(r.answer for r, y in known)
    return dict(
        n=len(rows),
        known=len(known),
        correct=correct,
        false_seats=false,
        positive=counts["s"],
        negative=counts["m"],
        unknown_reference=sum(r.answer == "u" for r, _ in rows),
        unknown_call=sum(y == "u" for _, y in rows),
        # Only one view per independent parent qualifies for this expression.
        zero_false_upper95=(
            1.0 - 0.05 ** (1.0 / counts["m"])
            if not false and counts["m"] and len({r.parent for r, _ in rows}) == len(rows)
            else None
        ),
        coverage=len(known) / len(rows) if rows else None,
        agreement=correct / len(known) if known else None,
    )


def assess(scope, proof):
    """Validate signatures even for rejected instruments. No threshold tuning here."""
    check(type(scope) is Scope and type(proof) is Certificate, "Unsigned qualification")
    refs = proof.references
    check(
        type(refs) is tuple
        and all(type(r) is Reference for r in refs)
        and scope.roster == roster(refs)
        and len(set(r.view for r in refs)) == len(refs),
        "Repeated or substituted challenge",
    )
    key = authenticate(
        scope.reference_key,
        proof.reference_signature,
        message(scope, "blind-rgb-reference", [asdict(r) for r in refs]),
    )
    lock = authenticate(
        scope.lock_key, proof.call_signature, message(scope, "pre-reveal-calls", proof.calls)
    )
    check(
        type(proof.calls) is tuple
        and len(refs) == len(proof.calls)
        and all(
            type(pair) is tuple and len(pair) == 2 and pair[0] == r.view and pair[1] in CALLS
            for r, pair in zip(refs, proof.calls, strict=True)
        ),
        "Missing or reordered challenge outcomes",
    )
    paired = [(r, c[1]) for r, c in zip(refs, proof.calls, strict=True)]
    live = [(r, c) for r, c in paired if r.live]
    isolated = [(r, c) for r, c in paired if not r.live]
    eligible = [(r, c) for r, c in live if r.clear is True]
    misses = [
        r
        for r, c in eligible
        if r.answer == "m" and c != "u" and r.failure in ("perch", "escape", "rotation")
    ]
    subsets = dict(live=live, isolated=isolated, eligible=eligible)
    stats = {k: summarize(rows) for k, rows in subsets.items()}
    failed = []
    parents = lambda rows: {r.parent for r, y in rows}
    if (
        len(live) != 24
        or len(isolated) != 24
        or len(parents(live)) != 24
        or parents(live) != parents(isolated)
    ):
        failed.append("incomplete_paired_roster")
    for k, x in stats.items():
        if (
            x["n"] < 16
            or x["known"] < 0.8 * x["n"]
            or x["correct"] < 0.9 * x["known"]
            or min(x["positive"], x["negative"]) < 3
            or x["false_seats"]
        ):
            failed.append(k)
    strata = {k: summarize([(r, c) for r, c in paired if k in r.strata]) for k in sorted(STRATA)}
    for k, x in strata.items():
        if not x["known"] or x["coverage"] < 0.8 or x["agreement"] < 0.9:
            failed.append("unsupported_" + k)
    if len({r.offset for r in misses}) < 2 or len({r.failure for r in misses}) < 2:
        failed.append("no_diverse_clear_misses")
    for k in ("pose_matched", "fine_height"):
        known = {r.answer for r, c in eligible if k in r.strata and c != "u"}
        if not {"s", "m"} <= known:
            failed.append("missing_clear_contrast_" + k)
    if not any(r.clear is False and "withdrawal_failure" in r.strata for r, _ in live):
        failed.append("no_observed_withdrawal_failure")
    return dict(
        scope=scope.identity(),
        reference=key,
        lock=lock,
        stats=stats,
        strata=strata,
        failures=failed,
        eligible=not failed,
    )


def require_qualified(scope, certificate):
    report = assess(scope, certificate)
    check(report["eligible"], "Unqualified RGB reviewer for this population")
    return digest(serial(report))
